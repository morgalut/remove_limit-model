"""Benchmark harness and measurement primitives (stage S13).

Measures only what this host can actually observe and records every hardware-gated figure as an
explicit blocked metric with ``value: null``. See ``docs/performance/README.md``.
"""

from .harness import (
    SCHEMA_VERSION,
    Arm,
    CacheBench,
    CacheOutcome,
    ClaimScope,
    Comparison,
    EvidenceSource,
    Fixture,
    PerformanceReport,
    QualityFinding,
    RawTrace,
    ScenarioResult,
    Verdict,
    blocked_quality_findings,
    compare_timings,
    digest_chain,
    fixture_payload,
    integrity_violations,
    load_trace,
    recompute_from_trace,
    relative_bias,
    run_interleaved,
    run_scenario,
    trace_consistency_violations,
)
from .metrics import (
    GPU_REQUIRED_METRICS,
    RELATIVE_NOISE_FLOOR,
    HARDWARE_GATED_METRICS,
    MIN_SAMPLES_FOR_COMPARISON,
    MIN_SAMPLES_FOR_SUMMARY,
    MODEL_REQUIRED_METRICS,
    HostProfile,
    Metric,
    MetricStatus,
    Sample,
    TimingStats,
    blocked_metric_block,
    measure_once,
)

__all__ = [
    "SCHEMA_VERSION", "Arm", "CacheBench", "CacheOutcome", "ClaimScope", "Comparison", "EvidenceSource",
    "Fixture", "GPU_REQUIRED_METRICS", "HARDWARE_GATED_METRICS", "HostProfile",
    "MIN_SAMPLES_FOR_COMPARISON", "MIN_SAMPLES_FOR_SUMMARY", "MODEL_REQUIRED_METRICS", "Metric",
    "MetricStatus", "PerformanceReport", "RELATIVE_NOISE_FLOOR", "QualityFinding", "RawTrace", "Sample", "ScenarioResult",
    "TimingStats", "Verdict", "blocked_metric_block", "blocked_quality_findings", "compare_timings",
    "digest_chain", "fixture_payload", "integrity_violations", "load_trace", "measure_once",
    "recompute_from_trace", "relative_bias", "run_interleaved", "run_scenario",
    "trace_consistency_violations",
]
