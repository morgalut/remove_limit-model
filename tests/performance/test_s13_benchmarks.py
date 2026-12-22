"""S13 tests: benchmark integrity, sample size, negative findings and the untested GPU status.

Test IDs are mapped in configs/requirements/traceability.json ("s13_tests"); this round declares
them in docs/stages/S13/test_ids.json for the lead to merge, so S13-T10 fails until that happens.

These tests are deliberately adversarial about this stage's own output. The temptation in a
benchmark stage is to let an unmeasured figure look measured and a scoped result read as a general
one, so most of what follows forges a report that cheats in exactly those ways and asserts that the
audit catches it. **This host has no GPU** (owner decision D-02): peak VRAM, GPU-seconds, TTFT,
tokens/s, model quality and safety are not measured anywhere here, and several tests exist only to
prove they cannot be.

The cache tests drive the real S05 singleflight over a real SQLite ledger and a real
content-addressed object store. There is no mock ledger in this file.
"""

from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.errors import InvariantViolation
from llm_optimizer.infrastructure.benchmarks import (
    GPU_REQUIRED_METRICS,
    HARDWARE_GATED_METRICS,
    MIN_SAMPLES_FOR_COMPARISON,
    MIN_SAMPLES_FOR_SUMMARY,
    MODEL_REQUIRED_METRICS,
    Arm,
    CacheBench,
    ClaimScope,
    Comparison,
    EvidenceSource,
    Fixture,
    HostProfile,
    Metric,
    MetricStatus,
    PerformanceReport,
    QualityFinding,
    RawTrace,
    TimingStats,
    Verdict,
    blocked_metric_block,
    blocked_quality_findings,
    compare_timings,
    integrity_violations,
    load_trace,
    recompute_from_trace,
    run_interleaved,
    trace_consistency_violations,
)
from llm_optimizer.infrastructure.schema_validation import load_schema, validate

RUNNER = ROOT / "benchmarks" / "performance" / "runner.py"
FIXTURES = ROOT / "benchmarks" / "performance" / "fixtures"
QUICK = FIXTURES / "cpu_digest_chain_quick.json"
FULL = FIXTURES / "cpu_digest_chain.json"


def quick_fixture() -> Fixture:
    return Fixture.load(QUICK)


def scope(n_baseline: int = 8, n_candidate: int = 8) -> ClaimScope:
    f = quick_fixture()
    return ClaimScope(fixture_id=f.fixture_id, fixture_digest=f.digest(),
                      host_digest="sha256:" + "a" * 64, host_description="fixture host",
                      n_baseline=n_baseline, n_candidate=n_candidate)


class _TmpCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s13-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)


def _fake_scenario(tmp: Path, name: str, values: list[float], *, fixture_id: str = "fx"):
    """A ScenarioResult built from chosen timings, for testing the comparison rules themselves."""
    from llm_optimizer.infrastructure.benchmarks.harness import ScenarioResult
    from llm_optimizer.infrastructure.benchmarks.metrics import Sample

    samples = tuple(
        Sample(index=i, wall_seconds=v, cpu_process_seconds=v, io_read_bytes=0, io_write_bytes=0,
               io_read_syscalls=0, io_write_syscalls=0, peak_rss_bytes_cumulative=1)
        for i, v in enumerate(values)
    )
    return ScenarioResult(scenario_id=name, fixture_id=fixture_id, description=name,
                          samples=samples, trace_path=str(tmp / f"{name}.jsonl"),
                          trace_digest="sha256:" + "b" * 64)


# ===========================================================================================
class S13_T01_UnmeasuredFieldsAreNeverPopulated(_TmpCase):
    """[S13-T01] A figure that was not measured can never be reported as a value, including zero."""

    def setUp(self) -> None:
        super().setUp()
        self.host = HostProfile.probe(ROOT)

    def test_this_host_really_has_no_gpu_and_no_inference_worker(self) -> None:
        """The premise of every blocked status below, probed rather than assumed."""
        self.assertFalse(self.host.gpu_present, "these tests assume a CPU-only host (D-02)")
        self.assertTrue(any(p for p, _ in self.host.gpu_probe), "the probe must check real paths")
        self.assertFalse(all(e for _p, e in self.host.gpu_probe))
        self.assertFalse(self.host.inference_worker_present,
                         "worker-packages/inference/ is absent in this tree (S06 finding F-24)")

    def test_measuring_a_gpu_metric_is_refused_on_this_host(self) -> None:
        for name in sorted(GPU_REQUIRED_METRICS | MODEL_REQUIRED_METRICS):
            with self.subTest(metric=name), self.assertRaises(InvariantViolation):
                Metric.measured(name, 1234, unit="bytes", host=self.host)

    def test_measuring_zero_is_refused_just_like_any_other_value(self) -> None:
        """The specific failure mode this stage must prevent: 0 bytes of VRAM 'measured'."""
        with self.assertRaises(InvariantViolation) as ctx:
            Metric.measured("peak_vram_bytes", 0, unit="bytes", host=self.host)
        self.assertIn("refusing to populate", str(ctx.exception))

    def test_a_blocked_metric_cannot_carry_a_value(self) -> None:
        with self.assertRaises(InvariantViolation):
            Metric(name="peak_vram_bytes", status=MetricStatus.BLOCKED, value=0,
                   blocked_reason="no gpu")
        with self.assertRaises(InvariantViolation):
            Metric(name="ttft_seconds", status=MetricStatus.BLOCKED, value=0.0,
                   blocked_reason="no gpu")

    def test_a_blocked_metric_must_say_why(self) -> None:
        for reason in (None, "", "   "):
            with self.subTest(reason=reason), self.assertRaises(InvariantViolation):
                Metric(name="peak_vram_bytes", status=MetricStatus.BLOCKED, blocked_reason=reason)

    def test_a_measured_metric_cannot_be_null_or_carry_a_blocked_reason(self) -> None:
        with self.assertRaises(InvariantViolation):
            Metric(name="wall_seconds", status=MetricStatus.MEASURED, value=None)
        with self.assertRaises(InvariantViolation):
            Metric(name="wall_seconds", status=MetricStatus.MEASURED, value=1.0,
                   blocked_reason="should not be here")

    def test_measured_zero_and_not_measured_are_distinguishable_records(self) -> None:
        measured = Metric.measured("procfs_io_counters_available", 0, unit="boolean", host=self.host)
        blocked = Metric.for_host("peak_vram_bytes", self.host)
        self.assertEqual(measured.to_dict()["status"], "measured")
        self.assertEqual(measured.to_dict()["value"], 0)
        self.assertEqual(blocked.to_dict()["status"], "blocked")
        self.assertIsNone(blocked.to_dict()["value"])
        self.assertNotEqual(measured.to_dict()["status"], blocked.to_dict()["status"])

    def test_every_hardware_gated_metric_is_declared_blocked_with_a_reason(self) -> None:
        block = blocked_metric_block(self.host)
        self.assertEqual(set(block), set(HARDWARE_GATED_METRICS))
        for name, rec in block.items():
            with self.subTest(metric=name):
                self.assertIsNone(rec["value"])
                self.assertEqual(rec["status"], "blocked")
                self.assertTrue(rec["blocked_reason"].strip())
                self.assertTrue(rec["requires"], "a blocked metric must name what it needs")

    def test_blocking_a_metric_this_host_can_measure_is_refused(self) -> None:
        """The guard works in both directions: do not hide a measurable figure behind 'blocked'."""
        with self.assertRaises(InvariantViolation):
            Metric.for_host("wall_seconds", self.host)

    def test_the_audit_catches_a_forged_vram_measurement(self) -> None:
        report = {"host": self.host.to_dict(),
                  "measured_metrics": {"peak_vram_bytes": {
                      "name": "peak_vram_bytes", "status": "measured", "value": 8589934592,
                      "unit": "bytes", "blocked_reason": None, "requires": [], "note": None}},
                  "blocked_metrics": blocked_metric_block(self.host),
                  "headline_findings": ["GPU STATUS: UNTESTED."]}
        problems = integrity_violations(report)
        self.assertTrue(any("peak_vram_bytes" in p and "gpu_present=False" in p for p in problems),
                        problems)

    def test_the_audit_catches_a_blocked_metric_that_smuggles_in_a_zero(self) -> None:
        report = {"host": self.host.to_dict(), "measured_metrics": {},
                  "blocked_metrics": {**blocked_metric_block(self.host),
                                      "peak_vram_bytes": {
                                          "name": "peak_vram_bytes", "status": "blocked",
                                          "value": 0, "unit": "bytes",
                                          "blocked_reason": "no gpu", "requires": ["gpu_device"],
                                          "note": None}},
                  "headline_findings": ["GPU STATUS: UNTESTED."]}
        self.assertTrue(any("not null" in p for p in integrity_violations(report)),
                        integrity_violations(report))

    def test_the_audit_catches_a_hardware_gated_metric_that_is_simply_missing(self) -> None:
        """Silence is not a status: omitting peak VRAM is as wrong as inventing it."""
        block = blocked_metric_block(self.host)
        block.pop("peak_vram_bytes")
        report = {"host": self.host.to_dict(), "measured_metrics": {}, "blocked_metrics": block,
                  "headline_findings": ["GPU STATUS: UNTESTED."]}
        self.assertTrue(any("silence is not a status" in p for p in integrity_violations(report)),
                        integrity_violations(report))

    def test_the_report_builder_refuses_to_record_a_gpu_measurement(self) -> None:
        report = PerformanceReport(self.host, command="x")
        with self.assertRaises(InvariantViolation):
            report.record_measured("tokens_per_second", 42.0, unit="tokens/s")


# ===========================================================================================
class S13_T02_SampleSizeAndDispersion(_TmpCase):
    """[S13-T02] Every timing carries n and a dispersion measure; one run is not a benchmark."""

    def test_an_empty_sample_produces_no_numbers(self) -> None:
        stats = TimingStats.from_samples([])
        self.assertEqual(stats.n, 0)
        self.assertFalse(stats.sufficient)
        for key in ("min", "max", "mean", "median", "stdev", "mad", "p95"):
            self.assertIsNone(stats.to_dict()[key], key)

    def test_a_single_run_is_marked_insufficient(self) -> None:
        stats = TimingStats.from_samples([0.5])
        self.assertEqual(stats.n, 1)
        self.assertFalse(stats.sufficient)
        self.assertIsNone(stats.stdev, "a single observation has no dispersion")

    def test_every_summary_reports_n_and_a_dispersion_measure(self) -> None:
        d = TimingStats.from_samples([1.0, 1.1, 1.2, 0.9, 1.05]).to_dict()
        self.assertEqual(d["n"], 5)
        self.assertTrue(d["sufficient_samples"])
        for key in ("stdev", "mad", "coefficient_of_variation", "p95", "median"):
            self.assertIsNotNone(d[key], key)
        self.assertEqual(d["minimum_samples_required"], MIN_SAMPLES_FOR_SUMMARY)

    def test_a_comparison_below_the_minimum_sample_size_reports_no_number(self) -> None:
        few = MIN_SAMPLES_FOR_COMPARISON - 1
        base = _fake_scenario(self.tmp, "base", [1.0] * few)
        cand = _fake_scenario(self.tmp, "cand", [0.1] * few)
        c = compare_timings("tiny", base, cand, scope=scope(few, few))
        self.assertIs(c.verdict, Verdict.INSUFFICIENT_SAMPLES)
        self.assertIsNone(c.ratio, "an under-powered comparison must not emit a ratio")
        self.assertIsNone(c.delta)
        self.assertIn("not a benchmark", c.rationale)

    def test_a_tenfold_difference_is_still_withheld_when_n_is_too_small(self) -> None:
        """Effect size does not buy a verdict: the sample size rule is unconditional."""
        base = _fake_scenario(self.tmp, "base", [10.0, 10.0])
        cand = _fake_scenario(self.tmp, "cand", [1.0, 1.0])
        self.assertIs(compare_timings("big", base, cand, scope=scope(2, 2)).verdict,
                      Verdict.INSUFFICIENT_SAMPLES)

    def test_a_verdict_without_a_ratio_cannot_be_given_one(self) -> None:
        for verdict in (Verdict.INSUFFICIENT_SAMPLES, Verdict.NO_MEASURABLE_DIFFERENCE):
            with self.subTest(verdict=verdict), self.assertRaises(InvariantViolation):
                Comparison("c", "a", "b", "wall_seconds", TimingStats.from_samples([1.0] * 8),
                           TimingStats.from_samples([1.0] * 8), verdict, scope(), 2.0, None, None, "r")

    def test_noise_within_the_dispersion_is_not_an_improvement(self) -> None:
        base = _fake_scenario(self.tmp, "base", [1.00, 1.05, 0.95, 1.02, 0.98, 1.01, 0.99, 1.03])
        cand = _fake_scenario(self.tmp, "cand", [1.01, 0.97, 1.04, 0.99, 1.00, 1.02, 0.96, 1.03])
        c = compare_timings("noise", base, cand, scope=scope())
        self.assertIs(c.verdict, Verdict.NO_MEASURABLE_DIFFERENCE)
        self.assertIsNone(c.ratio)
        self.assertIn("No improvement is claimed", c.rationale)

    def test_a_small_but_consistent_difference_is_withheld_below_the_noise_floor(self) -> None:
        """A 2 % difference with near-zero dispersion is still below this host's resolution."""
        base = _fake_scenario(self.tmp, "base", [1.000] * 8)
        cand = _fake_scenario(self.tmp, "cand", [0.980] * 8)
        self.assertIs(compare_timings("small", base, cand, scope=scope()).verdict,
                      Verdict.NO_MEASURABLE_DIFFERENCE)

    def test_a_measured_host_bias_raises_the_floor(self) -> None:
        """An A/A control that observed 30 % error must suppress a 20 % 'improvement'."""
        base = _fake_scenario(self.tmp, "base", [1.000] * 8)
        cand = _fake_scenario(self.tmp, "cand", [0.800] * 8)
        self.assertIs(compare_timings("c", base, cand, scope=scope()).verdict, Verdict.FASTER)
        self.assertIs(compare_timings("c", base, cand, scope=scope(), relative_floor=0.30).verdict,
                      Verdict.NO_MEASURABLE_DIFFERENCE)

    def test_the_audit_catches_a_verdict_asserted_from_too_few_samples(self) -> None:
        report = {"host": HostProfile.probe(ROOT).to_dict(), "measured_metrics": {},
                  "blocked_metrics": blocked_metric_block(HostProfile.probe(ROOT)),
                  "headline_findings": ["GPU STATUS: UNTESTED."],
                  "comparisons": [{
                      "comparison_id": "forged", "verdict": "faster",
                      "median_ratio_baseline_over_candidate": 5.0,
                      "baseline": {"n": 2}, "candidate": {"n": 2},
                      "applies_to": {"fixture_id": "f", "fixture_digest": "sha256:" + "a" * 64,
                                     "host_digest": "sha256:" + "b" * 64, "host_description": "h",
                                     "n_baseline": 2, "n_candidate": 2, "generalisable": False}}]}
        problems = integrity_violations(report)
        self.assertEqual(2, sum(1 for p in problems if "from only n=2" in p), problems)


# ===========================================================================================
class S13_T03_NoUniversalSpeedupClaim(_TmpCase):
    """[S13-T03] No comparison exists without the fixture, host and sample size it applies to."""

    def test_a_claim_scope_must_name_the_fixture_host_and_sample_size(self) -> None:
        good = scope().to_dict()
        for field in ("fixture_id", "fixture_digest", "host_digest", "host_description"):
            with self.subTest(missing=field), self.assertRaises(InvariantViolation):
                ClaimScope(**{**{k: good[k] for k in
                                ("fixture_id", "fixture_digest", "host_digest", "host_description")},
                              **{field: ""}, "n_baseline": 8, "n_candidate": 8})
        for n in ({"n_baseline": 0}, {"n_candidate": 0}):
            with self.subTest(n=n), self.assertRaises(InvariantViolation):
                ClaimScope(fixture_id="f", fixture_digest="d", host_digest="h",
                           host_description="x", **{"n_baseline": 8, "n_candidate": 8, **n})

    def test_a_comparison_cannot_be_built_without_a_scope(self) -> None:
        stats = TimingStats.from_samples([1.0] * 8)
        for bad in (None, "fixture cpu_digest_chain_v1"):
            with self.subTest(scope=bad), self.assertRaises(InvariantViolation):
                Comparison("c", "a", "b", "wall_seconds", stats, stats, Verdict.FASTER,
                           bad, 1.5, -0.1, 0.01, "r")  # type: ignore[arg-type]

    def test_every_scope_marks_itself_non_generalisable(self) -> None:
        d = scope().to_dict()
        self.assertIs(d["generalisable"], False)
        self.assertIn("Not generalisable", d["statement"])
        self.assertIn("n_baseline=8", d["statement"])

    def test_a_real_verdict_carries_the_scope_sentence_in_its_rationale(self) -> None:
        base = _fake_scenario(self.tmp, "base", [1.0] * 8)
        cand = _fake_scenario(self.tmp, "cand", [0.5] * 8)
        c = compare_timings("real", base, cand, scope=scope())
        self.assertIs(c.verdict, Verdict.FASTER)
        self.assertIn("Applies only to fixture", c.rationale)
        self.assertIn("Not generalisable", c.rationale)
        self.assertIn(quick_fixture().digest(), c.rationale)

    def test_the_audit_catches_a_comparison_with_no_scope(self) -> None:
        host = HostProfile.probe(ROOT)
        report = {"host": host.to_dict(), "measured_metrics": {},
                  "blocked_metrics": blocked_metric_block(host),
                  "headline_findings": ["GPU STATUS: UNTESTED."],
                  "comparisons": [{"comparison_id": "bare", "verdict": "faster",
                                   "median_ratio_baseline_over_candidate": 3.0,
                                   "baseline": {"n": 8}, "candidate": {"n": 8}}]}
        self.assertTrue(any("no applies_to scope" in p for p in integrity_violations(report)))

    def test_the_audit_catches_universal_speedup_phrasing_anywhere_in_the_report(self) -> None:
        host = HostProfile.probe(ROOT)
        for phrase in ("a universal speedup of 3x", "the DAG scheduler is always faster",
                       "overall speedup across the board"):
            with self.subTest(phrase=phrase):
                report = {"host": host.to_dict(), "measured_metrics": {},
                          "blocked_metrics": blocked_metric_block(host),
                          "headline_findings": ["GPU STATUS: UNTESTED.", phrase]}
                self.assertTrue(any("forbidden universal claim" in p
                                    for p in integrity_violations(report)), phrase)

    def test_a_real_generated_report_contains_no_universal_claim(self) -> None:
        report = self._real_report()
        self.assertEqual([], [p for p in integrity_violations(report)
                              if "universal" in p or "scope" in p])


    def _real_report(self) -> dict:
        host = HostProfile.probe(ROOT)
        fixture = quick_fixture()
        report = PerformanceReport(host, command="unit test")
        report.add_fixture(fixture)
        results = run_interleaved(
            [Arm("a", "arm a", lambda _i: {"r": fixture.run()}),
             Arm("b", "arm b", lambda _i: {"r": fixture.run()})],
            fixture.fixture_id, repetitions=MIN_SAMPLES_FOR_COMPARISON, raw_dir=self.tmp / "raw")
        for r in results.values():
            report.add_scenario(r)
        report.add_comparison(compare_timings(
            "aa", results["a"], results["b"],
            scope=report.scope_for(fixture, results["a"], results["b"])))
        for q in blocked_quality_findings(host):
            report.add_quality(q)
        return report.to_dict()


# ===========================================================================================
class S13_T04_NegativeFindingsAreFirstClass(_TmpCase):
    """[S13-T04] A regression is reported, not hidden, and 'no improvement' is a real outcome."""

    def test_slower_is_an_ordinary_verdict_with_a_ratio(self) -> None:
        base = _fake_scenario(self.tmp, "base", [1.0] * 8)
        cand = _fake_scenario(self.tmp, "cand", [2.0] * 8)
        c = compare_timings("slow", base, cand, scope=scope())
        self.assertIs(c.verdict, Verdict.SLOWER)
        self.assertTrue(c.is_regression)
        self.assertAlmostEqual(c.ratio, 0.5)
        self.assertGreater(c.delta, 0)

    def test_a_regression_is_surfaced_in_the_headline_findings(self) -> None:
        host = HostProfile.probe(ROOT)
        report = PerformanceReport(host, command="unit test")
        base = _fake_scenario(self.tmp, "base", [1.0] * 8)
        cand = _fake_scenario(self.tmp, "cand", [2.0] * 8)
        report.add_comparison(compare_timings("regressed", base, cand, scope=scope()))
        findings = report.headline_findings()
        self.assertTrue(any(f.startswith("REGRESSION:") and "regressed" in f for f in findings),
                        findings)

    def test_no_improvement_is_stated_rather_than_omitted(self) -> None:
        host = HostProfile.probe(ROOT)
        report = PerformanceReport(host, command="unit test")
        flat = [1.0, 1.01, 0.99, 1.0, 1.02, 0.98, 1.0, 1.01]
        report.add_comparison(compare_timings(
            "flat", _fake_scenario(self.tmp, "a", flat), _fake_scenario(self.tmp, "b", flat),
            scope=scope()))
        self.assertTrue(any(f.startswith("NO IMPROVEMENT:") for f in report.headline_findings()))

    def test_an_underpowered_comparison_is_stated_rather_than_omitted(self) -> None:
        host = HostProfile.probe(ROOT)
        report = PerformanceReport(host, command="unit test")
        report.add_comparison(compare_timings(
            "thin", _fake_scenario(self.tmp, "a", [1.0, 1.0]),
            _fake_scenario(self.tmp, "b", [0.1, 0.1]), scope=scope(2, 2)))
        self.assertTrue(any(f.startswith("NOT REPORTED:") for f in report.headline_findings()))

    def test_the_audit_catches_a_regression_hidden_from_the_findings(self) -> None:
        host = HostProfile.probe(ROOT)
        report = PerformanceReport(host, command="unit test")
        report.add_comparison(compare_timings(
            "regressed", _fake_scenario(self.tmp, "base", [1.0] * 8),
            _fake_scenario(self.tmp, "cand", [2.0] * 8), scope=scope()))
        doc = report.to_dict()
        self.assertEqual([], [p for p in integrity_violations(doc) if "regression" in p])
        # Now suppress the regression the way an over-eager report would.
        tampered = copy.deepcopy(doc)
        tampered["headline_findings"] = [f for f in tampered["headline_findings"]
                                         if not f.startswith("REGRESSION:")]
        self.assertTrue(any("not surfaced in headline_findings" in p
                            for p in integrity_violations(tampered)))

    def test_the_real_runner_reports_a_regression_when_caching_costs_more_than_recomputing(self) -> None:
        """The honest negative result for a cheap job: the cache hit is slower than the work.

        Serving a hit costs an S05 ledger transaction plus a hash verification. For the quick
        fixture that is more expensive than simply recomputing, so the harness must say 'slower'.
        This is measured here, not asserted from documentation; if the host were fast enough for the
        cache to win, the test still passes - what it forbids is the verdict being withheld.
        """
        out = self.tmp / "run"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), "--quick",
             "--repetitions", str(MIN_SAMPLES_FOR_COMPARISON)],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        by_id = {c["comparison_id"]: c for c in report["comparisons"]}
        verdict = by_id["direct_execution_vs_warm_cache_hit"]["verdict"]
        self.assertIn(verdict, {"faster", "slower", "no_measurable_difference"})
        if verdict == "slower":
            self.assertTrue(any("REGRESSION" in f and "direct_execution_vs_warm_cache_hit" in f
                                for f in report["headline_findings"]),
                            "a measured regression must appear in the headline findings")


# ===========================================================================================
class S13_T05_RawTracesReconstructEveryNumber(_TmpCase):
    """[S13-T05] Every reported statistic is recomputable from the retained raw trace."""

    def test_a_trace_is_never_overwritten(self) -> None:
        path = self.tmp / "t.jsonl"
        RawTrace(path).close()
        with self.assertRaises(InvariantViolation):
            RawTrace(path)

    def test_the_summary_is_recomputed_from_the_trace_alone(self) -> None:
        fixture = quick_fixture()
        results = run_interleaved(
            [Arm("solo", "one arm", lambda _i: {"r": fixture.run()})],
            fixture.fixture_id, repetitions=6, raw_dir=self.tmp)
        result = results["solo"]
        reported = result.to_dict()["wall_seconds"]
        recomputed = recompute_from_trace(result.trace_path, "wall_seconds",
                                          scenario_id="solo").to_dict()
        for key in ("n", "median", "mean", "p95", "min", "max", "stdev", "mad"):
            self.assertEqual(reported[key], recomputed[key], key)

    def test_every_repetition_is_in_the_trace_with_its_own_counters(self) -> None:
        fixture = quick_fixture()
        results = run_interleaved([Arm("solo", "one arm", lambda _i: {"r": fixture.run()})],
                                  fixture.fixture_id, repetitions=5, raw_dir=self.tmp)
        records = load_trace(results["solo"].trace_path)
        self.assertEqual(len(records), 5, "one record per repetition, warmups excluded")
        self.assertEqual([r["index"] for r in records], list(range(5)))
        for r in records:
            self.assertIn("wall_seconds", r)
            self.assertIn("cpu_process_seconds", r)
            self.assertIn("peak_rss_bytes_cumulative", r)
            self.assertIn("cumulative", r["peak_rss_note"],
                          "the RSS high-water mark must be labelled as not per-scenario")

    def test_a_tampered_trace_is_detected_by_its_digest(self) -> None:
        host = HostProfile.probe(ROOT)
        fixture = quick_fixture()
        report = PerformanceReport(host, command="unit test")
        results = run_interleaved([Arm("solo", "one arm", lambda _i: {"r": fixture.run()})],
                                  fixture.fixture_id, repetitions=5, raw_dir=self.tmp)
        report.add_scenario(results["solo"])
        doc = report.to_dict()
        self.assertEqual([], trace_consistency_violations(doc, self.tmp))
        Path(results["solo"].trace_path).write_text('{"scenario_id":"solo","wall_seconds":0.0}\n',
                                                    encoding="utf-8")
        problems = trace_consistency_violations(doc, self.tmp)
        self.assertTrue(any("digest mismatch" in p for p in problems), problems)
        self.assertTrue(any("!= trace" in p for p in problems), problems)

    def test_a_missing_trace_is_reported_rather_than_ignored(self) -> None:
        doc = {"scenarios": [{"scenario_id": "gone", "raw_trace": "raw/gone.jsonl",
                              "raw_trace_digest": "sha256:" + "c" * 64}]}
        self.assertTrue(any("is missing" in p for p in trace_consistency_violations(doc, self.tmp)))

    def test_the_runner_retains_one_trace_per_scenario(self) -> None:
        out = self.tmp / "run"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), "--quick", "--repetitions", "5"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual([], trace_consistency_violations(report, out))
        for s in report["scenarios"]:
            self.assertTrue((out / s["raw_trace"]).exists() or Path(s["raw_trace"]).exists())


# ===========================================================================================
class S13_T06_ColdVersusWarmCache(_TmpCase):
    """[S13-T06] Cold and warm cache measured through the real S05 singleflight and ledger."""

    def test_the_same_job_executes_once_and_is_then_served_from_cache(self) -> None:
        bench = CacheBench(self.tmp / "cw", quick_fixture())
        self.assertEqual(bench.request("shared-ancestor"), "executed")
        self.assertEqual(bench.request("shared-ancestor"), "cached")
        snap = bench.snapshot()
        self.assertEqual(snap["executed_jobs"], 1, "the warm request must not execute the job")
        self.assertEqual(snap["requested_jobs"], 2)
        self.assertEqual(snap["unique_semantic_keys"], 1)
        self.assertEqual(snap["by_class"]["operational"]["hit"], 1)
        self.assertEqual(snap["by_class"]["operational"]["miss"], 1)

    def test_the_counts_come_from_the_s05_telemetry_not_from_this_stage(self) -> None:
        """The numbers in the report must be S05's own, so there is one source of truth."""
        bench = CacheBench(self.tmp / "src", quick_fixture())
        bench.request("a")
        bench.request("a")
        outcome = bench.outcome().to_dict()
        snap = bench.snapshot()
        self.assertEqual(outcome["executed_jobs"], snap["executed_jobs"])
        self.assertEqual(outcome["requested_jobs"], snap["requested_jobs"])
        self.assertEqual(outcome["unique_semantic_keys"], snap["unique_semantic_keys"])

    def test_the_ledger_records_the_hit_as_an_auditable_event(self) -> None:
        bench = CacheBench(self.tmp / "ev", quick_fixture())
        bench.request("a")
        bench.request("a")
        events = [e for e in bench.ledger.events() if e[1] == "hit"]
        self.assertEqual(len(events), 1, bench.ledger.events())

    def test_the_cached_result_is_the_real_verified_fixture_output(self) -> None:
        fixture = quick_fixture()
        bench = CacheBench(self.tmp / "bytes", fixture)
        bench.request("a")
        entry = bench.ledger.entries()[0]
        payload = bench.sink.read(entry.result_digest).decode("ascii")
        self.assertTrue(bench.sink.verify(entry.result_digest))
        self.assertEqual(payload, f"a:{fixture.expected_result}")

    def test_paired_cold_and_warm_scenarios_record_their_source_per_repetition(self) -> None:
        fixture = quick_fixture()
        benches: dict[int, CacheBench] = {}
        results = run_interleaved(
            [Arm("cold", "cold", lambda i: {"source": benches[i].request("k")},
                 before=lambda i: benches.__setitem__(i, CacheBench(self.tmp / f"t{i}", fixture))),
             Arm("warm", "warm", lambda i: {"source": benches[i].request("k")})],
            fixture.fixture_id, repetitions=4, raw_dir=self.tmp / "raw", warmup=0)
        cold = [r["source"] for r in load_trace(results["cold"].trace_path)]
        warm = [r["source"] for r in load_trace(results["warm"].trace_path)]
        self.assertEqual(cold, ["executed"] * 4)
        self.assertEqual(warm, ["cached"] * 4)

    def test_the_interleaved_design_is_declared_in_the_scenario_counters(self) -> None:
        fixture = quick_fixture()
        results = run_interleaved([Arm("x", "x", lambda _i: None)], fixture.fixture_id,
                                  repetitions=3, raw_dir=self.tmp / "raw2")
        counters = results["x"].to_dict()["counters"]
        self.assertEqual(counters["design"], "interleaved")
        self.assertIn("warmup_repetitions", counters)

    def test_a_block_design_bias_would_be_visible_as_an_aa_control_failure(self) -> None:
        """The A/A control is the method's own regression test; it must be able to fail."""
        biased = compare_timings(
            "aa", _fake_scenario(self.tmp, "a", [1.00] * 8), _fake_scenario(self.tmp, "b", [0.80] * 8),
            scope=scope())
        self.assertIs(biased.verdict, Verdict.FASTER,
                      "an A/A control that found a 20% difference must report it, not absorb it")


# ===========================================================================================
class S13_T07_DuplicateJobsAndCacheThrash(_TmpCase):
    """[S13-T07] A shared ancestor executes once; distinct keys never reuse; eviction re-executes."""

    def test_many_concurrent_callers_of_one_key_execute_it_once(self) -> None:
        bench = CacheBench(self.tmp / "dup", quick_fixture())
        detail = bench.duplicates("shared-ancestor", 8)
        self.assertEqual(detail["executed_sources"], 1,
                         f"exactly one caller may execute: {detail['sources']}")
        snap = bench.snapshot()
        self.assertEqual(snap["executed_jobs"], 1)
        self.assertEqual(snap["requested_jobs"], 8)
        self.assertEqual(snap["unique_semantic_keys"], 1)
        self.assertEqual(snap["semantic_duplicates"], 7)

    def test_distinct_keys_share_nothing_the_no_shared_prefix_control(self) -> None:
        """The negative control for the duplicate result: without a shared key there is no reuse."""
        bench = CacheBench(self.tmp / "nsp", quick_fixture())
        sources = [bench.request(f"distinct-{i}") for i in range(8)]
        self.assertEqual(sources, ["executed"] * 8)
        snap = bench.snapshot()
        self.assertEqual(snap["executed_jobs"], 8)
        self.assertEqual(snap["unique_semantic_keys"], 8)
        self.assertEqual(snap["by_class"]["operational"]["hit"], 0)
        self.assertEqual(snap["semantic_duplicates"], 0)

    def test_distinct_labels_really_produce_distinct_semantic_keys(self) -> None:
        bench = CacheBench(self.tmp / "keys", quick_fixture())
        keys = {bench.key(f"distinct-{i}") for i in range(8)}
        self.assertEqual(len(keys), 8)
        self.assertEqual(bench.key("same"), bench.key("same"), "the key must be deterministic")

    def test_eviction_under_a_quota_forces_re_execution(self) -> None:
        bench = CacheBench(self.tmp / "thrash", quick_fixture())
        for i in range(6):
            bench.request(f"t{i}")
        before = bench.snapshot()["executed_jobs"]
        self.assertEqual(before, 6)
        used = bench.used_bytes()
        self.assertGreater(used, 0)
        eviction = bench.evict_to(used // 6)
        self.assertGreater(eviction["evicted_keys"], 0, eviction)
        self.assertGreater(eviction["bytes_freed"], 0, "evicted objects must actually be deleted")
        again = [bench.request(f"t{i}") for i in range(6)]
        after = bench.snapshot()["executed_jobs"]
        self.assertEqual(after - before, eviction["evicted_keys"],
                         f"every evicted key must be recomputed exactly once: {again}")

    def test_thrash_is_measured_against_the_real_ledger_and_object_store(self) -> None:
        bench = CacheBench(self.tmp / "real", quick_fixture())
        bench.request("t0")
        self.assertTrue((self.tmp / "real" / "ledger.sqlite3").exists())
        objects = list((self.tmp / "real" / "cas" / "objects").rglob("*"))
        self.assertTrue([p for p in objects if p.is_file()], "the sink must hold a real object")
        bench.evict_to(0)
        self.assertTrue(any(e[1] == "evict" for e in bench.ledger.events()),
                         "eviction must be recorded in the ledger's append-only event log")

    def test_an_unquotaed_usage_probe_evicts_nothing(self) -> None:
        bench = CacheBench(self.tmp / "probe", quick_fixture())
        bench.request("t0")
        before = len(bench.ledger.entries())
        bench.used_bytes()
        self.assertEqual(len(bench.ledger.entries()), before)
        self.assertEqual(bench.snapshot()["evictions"], 0)


# ===========================================================================================
class S13_T08_QualityAndSafety(_TmpCase):
    """[S13-T08] Quality and safety are blocked here, and a supplied regression is never hidden."""

    def test_quality_and_safety_are_blocked_on_this_host(self) -> None:
        host = HostProfile.probe(ROOT)
        findings = blocked_quality_findings(host)
        self.assertTrue(findings)
        for f in findings:
            with self.subTest(metric=f.metric_id):
                self.assertIs(f.source, EvidenceSource.BLOCKED)
                self.assertIsNone(f.baseline_value)
                self.assertIsNone(f.candidate_value)
                self.assertIsNone(f.retention)
                self.assertEqual(f.verdict, "blocked")
                self.assertFalse(f.is_regression)
                self.assertIn("D-02", f.blocked_reason or "")

    def test_a_blocked_finding_cannot_carry_values(self) -> None:
        with self.assertRaises(InvariantViolation):
            QualityFinding("quality_retention", EvidenceSource.BLOCKED, 1.0, 0.5, 0.99,
                           blocked_reason="no worker")

    def test_a_non_blocked_finding_needs_both_values_and_a_scope(self) -> None:
        with self.assertRaises(InvariantViolation):
            QualityFinding("quality_retention", EvidenceSource.FIXTURE, 1.0, None, 0.99,
                           scope=scope())
        with self.assertRaises(InvariantViolation):
            QualityFinding("quality_retention", EvidenceSource.FIXTURE, 1.0, 0.5, 0.99)

    def test_a_quality_regression_is_reported_with_a_gate_blocking_flag(self) -> None:
        """Values are labelled source='fixture': this exercises the reporting path, it is not data."""
        finding = QualityFinding("quality_retention", EvidenceSource.FIXTURE,
                                 baseline_value=0.82, candidate_value=0.77,
                                 minimum_retention=0.99, scope=scope())
        self.assertEqual(finding.verdict, "regression")
        self.assertTrue(finding.is_regression)
        self.assertTrue(finding.to_dict()["gate_blocking"])
        self.assertEqual(finding.to_dict()["source"], "fixture")
        self.assertAlmostEqual(finding.retention, 0.77 / 0.82)

    def test_retention_at_the_threshold_is_not_a_regression(self) -> None:
        f = QualityFinding("quality_retention", EvidenceSource.FIXTURE, 1.0, 0.99, 0.99,
                           scope=scope())
        self.assertEqual(f.verdict, "no_regression")
        self.assertFalse(f.to_dict()["gate_blocking"])

    def test_a_lower_is_better_safety_metric_regresses_when_it_rises(self) -> None:
        worse = QualityFinding("unsafe_completion_rate", EvidenceSource.FIXTURE,
                               baseline_value=0.01, candidate_value=0.40, minimum_retention=0.99,
                               higher_is_better=False, scope=scope())
        self.assertEqual(worse.verdict, "regression")

    def test_a_quality_regression_appears_in_the_headline_findings(self) -> None:
        report = PerformanceReport(HostProfile.probe(ROOT), command="unit test")
        report.add_quality(QualityFinding("quality_retention", EvidenceSource.FIXTURE, 0.9, 0.5,
                                          0.99, scope=scope()))
        findings = report.headline_findings()
        self.assertTrue(any("QUALITY/SAFETY REGRESSION" in f for f in findings), findings)

    def test_the_audit_catches_a_quality_regression_hidden_from_the_findings(self) -> None:
        report = PerformanceReport(HostProfile.probe(ROOT), command="unit test")
        report.add_quality(QualityFinding("quality_retention", EvidenceSource.FIXTURE, 0.9, 0.5,
                                          0.99, scope=scope()))
        doc = report.to_dict()
        doc["headline_findings"] = [f for f in doc["headline_findings"]
                                    if "QUALITY/SAFETY REGRESSION" not in f]
        self.assertTrue(any("not surfaced in headline_findings" in p
                            for p in integrity_violations(doc)))

    def test_the_runner_claims_no_quality_or_safety_result(self) -> None:
        out = self.tmp / "run"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), "--quick", "--repetitions", "5"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(report["quality_and_safety"])
        for q in report["quality_and_safety"]:
            self.assertEqual(q["source"], "blocked", q)
            self.assertEqual(q["verdict"], "blocked", q)
            self.assertIsNone(q["baseline_value"])
            self.assertIsNone(q["candidate_value"])
            self.assertIsNone(q["retention"])


# ===========================================================================================
class S13_T09_ReportContractAndOfflineRunner(_TmpCase):
    """[S13-T09] The report validates against its schema, states the untested GPU status, and
    the runner executes offline on CPU with no heavy import."""

    def test_the_core_benchmark_package_imports_nothing_heavy(self) -> None:
        pkg = ROOT / "src" / "llm_optimizer" / "infrastructure" / "benchmarks"
        banned = re.compile(r"^\s*(?:import|from)\s+(torch|transformers|numpy|pydantic|vllm|peft|"
                            r"datasets|pytest|requests|urllib3|httpx)\b", re.MULTILINE)
        for path in sorted(pkg.glob("*.py")) + [RUNNER]:
            with self.subTest(file=path.name):
                self.assertIsNone(banned.search(path.read_text(encoding="utf-8")))
        for name in ("torch", "transformers", "numpy", "pydantic"):
            self.assertNotIn(name, sys.modules, f"{name} must not be imported by the core")

    def test_the_benchmark_path_imports_no_network_or_subprocess_module(self) -> None:
        """Checked on import statements, not on prose: a comment saying 'no subprocess' is not a bug."""
        network = re.compile(
            r"^\s*(?:import|from)\s+(urllib|socket|ssl|http|ftplib|smtplib|telnetlib|asyncio|"
            r"subprocess|multiprocessing|xmlrpc)\b", re.MULTILINE)
        paths = sorted((ROOT / "src" / "llm_optimizer" / "infrastructure" / "benchmarks").glob("*.py"))
        for path in paths + [RUNNER]:
            with self.subTest(file=path.name):
                found = network.search(path.read_text(encoding="utf-8"))
                self.assertIsNone(found, f"{path.name} imports {found.group(1) if found else ''}")

    def test_the_fixtures_are_deterministic_and_verify_against_their_recorded_result(self) -> None:
        for path in (QUICK, FULL):
            with self.subTest(fixture=path.name):
                f = Fixture.load(path)
                self.assertIsNotNone(f.expected_result)
                self.assertEqual(f.verify(), f.expected_result)
                self.assertEqual(f.run(), f.run(), "the workload must be deterministic")
                self.assertTrue(f.digest().startswith("sha256:"))

    def test_a_tampered_fixture_is_caught_by_its_expected_result(self) -> None:
        f = Fixture.load(QUICK)
        bad = Fixture(f.fixture_id, f.description, f.seed, f.payload_bytes, f.rounds + 1,
                      f.expected_result)
        with self.assertRaises(InvariantViolation):
            bad.verify()
        self.assertNotEqual(bad.digest(), f.digest(), "a changed fixture must change its digest")

    def test_the_runner_executes_end_to_end_and_passes_its_own_audit(self) -> None:
        out = self.tmp / "run"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), "--quick", "--repetitions", "5"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("audit            : schema OK", proc.stdout)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        schema = load_schema(ROOT / "schemas", "performance_report")
        self.assertEqual([], validate(report, schema))
        self.assertEqual([], integrity_violations(report))
        self.assertEqual([], trace_consistency_violations(report, out))

    def test_the_runner_refuses_to_overwrite_an_existing_report(self) -> None:
        out = self.tmp / "run"
        args = [sys.executable, str(RUNNER), "--out", str(out), "--quick", "--repetitions", "5"]
        self.assertEqual(subprocess.run(args, capture_output=True, text=True, cwd=str(ROOT),
                                        timeout=300).returncode, 0)
        second = subprocess.run(args, capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertEqual(second.returncode, 2)
        self.assertIn("immutable", second.stderr)

    def test_the_untested_gpu_status_is_prominent(self) -> None:
        out = self.tmp / "run"
        proc = subprocess.run(
            [sys.executable, str(RUNNER), "--out", str(out), "--quick", "--repetitions", "5"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["gpu_status"]["status"], "blocked_no_device")
        self.assertEqual(report["gpu_status"]["owner_decision"], "D-02")
        self.assertFalse(report["gpu_status"]["gpu_present"])
        self.assertTrue(report["gpu_status"]["probe"])
        first = report["headline_findings"][0]
        self.assertTrue(first.startswith("GPU STATUS: UNTESTED"), first)
        self.assertIn("GPU STATUS: UNTESTED", proc.stdout + json.dumps(report))
        for name in sorted(HARDWARE_GATED_METRICS):
            self.assertIn(name, report["blocked_metrics"])
            self.assertIsNone(report["blocked_metrics"][name]["value"])

    def test_the_report_states_how_to_reproduce_it(self) -> None:
        out = self.tmp / "run"
        subprocess.run([sys.executable, str(RUNNER), "--out", str(out), "--quick",
                        "--repetitions", "5"], capture_output=True, text=True, cwd=str(ROOT),
                       timeout=300)
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        repro = report["reproduction"]
        self.assertIn("benchmarks/performance/runner.py", repro["command"])
        self.assertIs(repro["offline"], True)
        self.assertTrue(repro["notes"])
        self.assertTrue(any(quick_fixture().digest() in n for n in repro["notes"]),
                        "the fixture digest must be part of the reproduction instructions")
        self.assertTrue(report["fixtures"][0]["digest"].startswith("sha256:"))

    def test_the_performance_documentation_carries_the_reproduction_instructions(self) -> None:
        doc = (ROOT / "docs" / "performance" / "README.md").read_text(encoding="utf-8")
        self.assertIn("python3 benchmarks/performance/runner.py", doc)
        self.assertIn(Fixture.load(FULL).digest(), doc)
        self.assertIn("D-02", doc)
        for blocked in ("peak_vram_bytes", "ttft_seconds", "tokens_per_second"):
            self.assertIn(blocked, doc)


# ===========================================================================================
class S13_T10_Traceability(unittest.TestCase):
    """[S13-T10] every S13 test ID is declared, mapped to a requirement and implemented."""

    def test_s13_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr.get("s13_tests", {}))
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S13-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S13-T\d{2})\]", source))
        self.assertEqual(declared, implemented)

    def test_the_stage_declaration_is_self_consistent(self) -> None:
        """Runs today: docs/stages/S13/test_ids.json is what the lead merges into traceability."""
        decl = json.loads((ROOT / "docs/stages/S13/test_ids.json").read_text(encoding="utf-8"))
        declared = set(decl["s13_tests"])
        mapped = {t for ids in decl["requirement_mappings"].values() for t in ids}
        self.assertEqual(declared, mapped, "every declared id must map to a requirement")
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        self.assertEqual(declared, set(re.findall(r"\[(S13-T\d{2})\]", source)))
        known = {r["id"] for r in json.loads(
            (ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))["requirements"]}
        self.assertTrue(set(decl["requirement_mappings"]) <= known,
                        set(decl["requirement_mappings"]) - known)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
