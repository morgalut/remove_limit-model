"""Reproducible benchmark harness (stage S13, spec section 18).

Design rules, all of them enforced by code rather than by convention:

1. **Raw traces are the source of truth.** Every repetition is appended to a JSONL trace before any
   summary exists. :func:`recompute_from_trace` reconstructs any reported statistic from that file,
   and the report carries the trace's SHA-256 so a reviewer can check the pair.
2. **No comparison without a scope.** A :class:`Comparison` cannot be constructed without a
   :class:`ClaimScope` naming the exact fixture, its digest, the host profile and both sample sizes.
   There is no code path that emits a bare speedup number.
3. **No comparison below a minimum sample size.** Below :data:`MIN_SAMPLES_FOR_COMPARISON` the
   verdict is ``insufficient_samples`` and the ratio is ``None``.
4. **A regression is a first-class verdict.** ``slower`` and ``regression`` are ordinary outcomes
   that the report format can express, and :func:`integrity_violations` fails a report that holds a
   regression without surfacing it in ``headline_findings``.
5. **Blocked is not zero.** Every hardware-gated figure is a blocked :class:`Metric` with
   ``value: null`` and a reason. See ``metrics.py``.

The cache scenarios drive the real S05 singleflight over a real SQLite ledger and a real
content-addressed sink - there is no mock ledger anywhere in this module.
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ...domain.canonical import digest_of, sha256_hex
from ...domain.errors import InvariantViolation, ReasonCode
from ...domain.job import CacheClass, CacheScope, semantic_key
from ...ports.worker import WorkerOutcome
from ..compute.cache_store import LocalArtifactSink, evict_to_quota
from ..compute.ledger import ComputeLedger
from ..compute.singleflight import FlightRequest, SingleFlight
from ..compute.telemetry import ComputeTelemetry
from ..persistence.sqlite import utc_now
from .metrics import (
    MIN_SAMPLES_FOR_COMPARISON,
    PEAK_RSS_NOTE,
    RELATIVE_NOISE_FLOOR,
    HostProfile,
    Metric,
    Sample,
    TimingStats,
    blocked_metric_block,
    measure_once,
    peak_host_rss_bytes,
    read_procfs_io,
)

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- reference workload
def digest_chain(payload: bytes, rounds: int) -> str:
    """Deterministic, CPU-bound, stdlib-only reference workload.

    Chained SHA-256 over a fixed payload. Chosen because it is pure CPU, has no I/O or allocation
    noise, is bit-for-bit reproducible on any host, and its result is verifiable - so a reviewer can
    confirm the work was actually performed and not short-circuited.
    """
    if rounds < 1:
        raise InvariantViolation("rounds must be >= 1")
    acc = payload
    for _ in range(rounds):
        acc = hashlib.sha256(acc).digest() + payload[:32]
    return "sha256:" + sha256_hex(acc)


def fixture_payload(seed: int, size_bytes: int) -> bytes:
    """A deterministic payload derived from ``seed`` - no RNG, no files, reproducible everywhere."""
    if size_bytes < 1:
        raise InvariantViolation("payload must be at least one byte")
    out = bytearray()
    block = hashlib.sha256(str(seed).encode("ascii")).digest()
    while len(out) < size_bytes:
        out.extend(block)
        block = hashlib.sha256(block).digest()
    return bytes(out[:size_bytes])


@dataclass(frozen=True)
class Fixture:
    """A preregistered workload definition. Its digest is what a comparison's scope names."""

    fixture_id: str
    description: str
    seed: int
    payload_bytes: int
    rounds: int
    expected_result: str | None = None

    @classmethod
    def load(cls, path: Path | str) -> "Fixture":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f: raw[f] for f in ("fixture_id", "description", "seed", "payload_bytes", "rounds") if f in raw}
        return cls(expected_result=raw.get("expected_result"), **known)

    def identity(self) -> dict[str, Any]:
        return {"fixture_id": self.fixture_id, "seed": self.seed,
                "payload_bytes": self.payload_bytes, "rounds": self.rounds}

    def digest(self) -> str:
        return digest_of(self.identity())

    def payload(self) -> bytes:
        return fixture_payload(self.seed, self.payload_bytes)

    def run(self) -> str:
        return digest_chain(self.payload(), self.rounds)

    def verify(self) -> str:
        """Run the fixture and check it against its recorded expected result."""
        got = self.run()
        if self.expected_result is not None and got != self.expected_result:
            raise InvariantViolation(
                f"fixture {self.fixture_id} produced {got}, expected {self.expected_result}")
        return got

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity(), "description": self.description,
                "digest": self.digest(), "expected_result": self.expected_result}


# --------------------------------------------------------------------------- raw traces
class RawTrace:
    """Append-only JSONL trace. Written before any summary is computed, never rewritten."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            raise InvariantViolation(f"raw trace {self.path} already exists; traces are never overwritten")
        self._fh = self.path.open("w", encoding="utf-8")
        self._count = 0

    def append(self, record: Mapping[str, Any]) -> None:
        self._fh.write(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
        self._count += 1

    @property
    def count(self) -> int:
        return self._count

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()

    def digest(self) -> str:
        self.close()
        return "sha256:" + sha256_hex(self.path.read_bytes())

    def __enter__(self) -> "RawTrace":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def load_trace(path: Path | str) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def recompute_from_trace(path: Path | str, metric: str = "wall_seconds", *,
                         scenario_id: str | None = None) -> TimingStats:
    """Rebuild a summary statistic from the raw trace alone. Used by the tests to audit the report."""
    records = load_trace(path)
    if scenario_id is not None:
        records = [r for r in records if r.get("scenario_id") == scenario_id]
    values = [r[metric] for r in records if r.get(metric) is not None]
    return TimingStats.from_samples(values)


# --------------------------------------------------------------------------- scenarios
@dataclass(frozen=True)
class ScenarioResult:
    scenario_id: str
    fixture_id: str
    description: str
    samples: tuple[Sample, ...]
    trace_path: str
    trace_digest: str
    counters: Mapping[str, Any] = field(default_factory=dict)

    @property
    def wall(self) -> TimingStats:
        return TimingStats.from_samples([s.wall_seconds for s in self.samples])

    @property
    def cpu(self) -> TimingStats:
        return TimingStats.from_samples([s.cpu_process_seconds for s in self.samples])

    def with_trace_digest(self, digest: str) -> "ScenarioResult":
        """Attach the closed trace's SHA-256. Called once the trace file is final."""
        return replace(self, trace_digest=digest)

    def to_dict(self) -> dict[str, Any]:
        io_reads = [s.io_read_bytes for s in self.samples if s.io_read_bytes is not None]
        io_writes = [s.io_write_bytes for s in self.samples if s.io_write_bytes is not None]
        return {
            "scenario_id": self.scenario_id,
            "fixture_id": self.fixture_id,
            "description": self.description,
            "repetitions": len(self.samples),
            "wall_seconds": self.wall.to_dict(),
            "cpu_process_seconds": self.cpu.to_dict(),
            "io": {
                "read_bytes_total": sum(io_reads) if io_reads else None,
                "write_bytes_total": sum(io_writes) if io_writes else None,
                "source": "/proc/self/io" if io_reads or io_writes else None,
            },
            "peak_host_rss_bytes": max(s.peak_rss_bytes_cumulative for s in self.samples),
            "peak_host_rss_note": PEAK_RSS_NOTE,
            "counters": dict(self.counters),
            "raw_trace": self.trace_path,
            "raw_trace_digest": self.trace_digest,
        }


def run_scenario(scenario_id: str, fixture_id: str, description: str,
                 work: Callable[[int], Mapping[str, Any] | None], *, repetitions: int,
                 trace: RawTrace, counters: Mapping[str, Any] | None = None,
                 warmup: int = 0, before: Callable[[int], None] | None = None) -> ScenarioResult:
    """Run ``work`` ``repetitions`` times, writing each repetition to ``trace`` as it happens.

    ``before`` runs outside the timed region, so per-repetition setup (creating a fresh ledger for a
    cold-cache trial, for instance) is never charged to the measurement.
    """
    if repetitions < 1:
        raise InvariantViolation("a scenario needs at least one repetition")
    for i in range(warmup):
        if before is not None:
            before(-1 - i)
        work(-1 - i)
    samples: list[Sample] = []
    for i in range(repetitions):
        if before is not None:
            before(i)
        sample = measure_once(i, lambda: work(i))
        samples.append(sample)
        trace.append({"scenario_id": scenario_id, "fixture_id": fixture_id, **sample.to_dict()})
    return ScenarioResult(scenario_id=scenario_id, fixture_id=fixture_id, description=description,
                          samples=tuple(samples), trace_path=str(trace.path),
                          trace_digest="", counters=dict(counters or {}))


@dataclass(frozen=True)
class Arm:
    """One condition of a paired experiment."""

    scenario_id: str
    description: str
    work: Callable[[int], Mapping[str, Any] | None]
    before: Callable[[int], None] | None = None


def run_interleaved(arms: Sequence[Arm], fixture_id: str, *, repetitions: int, raw_dir: Path,
                    warmup: int = 1, alternate_order: bool = False) -> dict[str, ScenarioResult]:
    """Run paired conditions round-robin instead of one block after the other.

    A block design (all of A, then all of B) confounds the condition with elapsed time: CPU
    frequency scaling, page-cache state and interpreter warm-up all drift during the run, and the
    arm that ran second gets the benefit. The first version of this harness used a block design and
    its own A/A control caught it - two runs of an identical workload differed by 6.3 %, which the
    significance rule then reported as a real speedup (S13 finding F-31).

    Interleaving spreads that drift across both arms. ``alternate_order`` additionally swaps which
    arm goes first on odd repetitions, which removes the residual within-repetition ordering bias;
    it is only valid where the arms are independent (an A/A control), not where one arm must precede
    the other by construction (a cache must be filled before it can be warm).
    """
    if repetitions < 1:
        raise InvariantViolation("a paired experiment needs at least one repetition")
    if len({a.scenario_id for a in arms}) != len(arms):
        raise InvariantViolation("arm scenario ids must be unique")
    traces = {a.scenario_id: RawTrace(Path(raw_dir) / f"{a.scenario_id}.jsonl") for a in arms}
    samples: dict[str, list[Sample]] = {a.scenario_id: [] for a in arms}
    try:
        for i in range(-warmup, repetitions):
            order = list(arms)
            if alternate_order and i % 2 == 1:
                order.reverse()
            for arm in order:
                if arm.before is not None:
                    arm.before(i)
                if i < 0:
                    arm.work(i)
                    continue
                sample = measure_once(i, lambda a=arm: a.work(i))
                samples[arm.scenario_id].append(sample)
                traces[arm.scenario_id].append(
                    {"scenario_id": arm.scenario_id, "fixture_id": fixture_id, **sample.to_dict()})
    finally:
        for trace in traces.values():
            trace.close()
    out: dict[str, ScenarioResult] = {}
    for arm in arms:
        trace = traces[arm.scenario_id]
        out[arm.scenario_id] = ScenarioResult(
            scenario_id=arm.scenario_id, fixture_id=fixture_id, description=arm.description,
            samples=tuple(samples[arm.scenario_id]), trace_path=str(trace.path),
            trace_digest=trace.digest(),
            counters={"design": "interleaved", "alternating_order": alternate_order,
                      "warmup_repetitions": warmup},
        )
    return out


# --------------------------------------------------------------------------- comparisons
class Verdict(str, Enum):
    FASTER = "faster"
    SLOWER = "slower"
    NO_MEASURABLE_DIFFERENCE = "no_measurable_difference"
    INSUFFICIENT_SAMPLES = "insufficient_samples"


@dataclass(frozen=True)
class ClaimScope:
    """The exact boundary of a comparison. A comparison cannot exist without one."""

    fixture_id: str
    fixture_digest: str
    host_digest: str
    host_description: str
    n_baseline: int
    n_candidate: int

    def __post_init__(self) -> None:
        for name in ("fixture_id", "fixture_digest", "host_digest", "host_description"):
            if not str(getattr(self, name) or "").strip():
                raise InvariantViolation(f"a claim scope must name {name}")
        if self.n_baseline < 1 or self.n_candidate < 1:
            raise InvariantViolation("a claim scope must name a non-zero sample size on both sides")

    def sentence(self) -> str:
        return (f"Applies only to fixture {self.fixture_id} ({self.fixture_digest}) on host "
                f"{self.host_description} [{self.host_digest}], n_baseline={self.n_baseline}, "
                f"n_candidate={self.n_candidate}. Not generalisable to other fixtures, model sizes "
                f"or hardware.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_id": self.fixture_id,
            "fixture_digest": self.fixture_digest,
            "host_digest": self.host_digest,
            "host_description": self.host_description,
            "n_baseline": self.n_baseline,
            "n_candidate": self.n_candidate,
            "generalisable": False,
            "statement": self.sentence(),
        }


@dataclass(frozen=True)
class Comparison:
    comparison_id: str
    baseline_scenario: str
    candidate_scenario: str
    metric: str
    baseline: TimingStats
    candidate: TimingStats
    verdict: Verdict
    scope: ClaimScope
    ratio: float | None
    delta: float | None
    threshold: float | None
    rationale: str

    def __post_init__(self) -> None:
        if not isinstance(self.scope, ClaimScope):
            raise InvariantViolation("a comparison must carry a ClaimScope")
        if self.verdict in (Verdict.INSUFFICIENT_SAMPLES, Verdict.NO_MEASURABLE_DIFFERENCE) \
                and self.ratio is not None:
            raise InvariantViolation(
                f"verdict {self.verdict.value} must not carry a ratio ({self.ratio!r})")

    @property
    def is_regression(self) -> bool:
        return self.verdict is Verdict.SLOWER

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_id": self.comparison_id,
            "baseline_scenario": self.baseline_scenario,
            "candidate_scenario": self.candidate_scenario,
            "metric": self.metric,
            "verdict": self.verdict.value,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "median_ratio_baseline_over_candidate": self.ratio,
            "median_delta_seconds": self.delta,
            "significance_threshold_seconds": self.threshold,
            "rationale": self.rationale,
            "applies_to": self.scope.to_dict(),
            "minimum_samples_required": MIN_SAMPLES_FOR_COMPARISON,
        }


def relative_bias(a: ScenarioResult, b: ScenarioResult, metric: str = "wall_seconds") -> float | None:
    """The relative median difference between two arms of an A/A control.

    Run on two identical conditions this is pure measurement error, so it is the smallest relative
    difference this host can actually resolve today. :func:`compare_timings` takes it as the
    ``relative_floor``, which is how the harness calibrates itself instead of trusting a constant.
    """
    sa = a.wall if metric == "wall_seconds" else a.cpu
    sb = b.wall if metric == "wall_seconds" else b.cpu
    if not sa.median or sb.median is None:
        return None
    return abs(sb.median - sa.median) / sa.median


def compare_timings(comparison_id: str, baseline: ScenarioResult, candidate: ScenarioResult, *,
                    scope: ClaimScope, metric: str = "wall_seconds",
                    relative_floor: float = RELATIVE_NOISE_FLOOR) -> Comparison:
    """Compare two scenarios on one metric. Returns a verdict, including the negative ones.

    Significance rule (deliberately conservative and fully explainable, no SciPy): the medians must
    differ by more than *both* the summed median-absolute-deviations of the two samples and a
    relative noise floor. Anything else is ``no_measurable_difference`` - which is a real result, not
    a failure.

    ``relative_floor`` defaults to :data:`RELATIVE_NOISE_FLOOR` but should be raised to the bias
    actually observed by an A/A control on this host (see :func:`relative_bias`). A floor below the
    host's own measurement error turns noise into a reported speedup.
    """
    base = baseline.wall if metric == "wall_seconds" else baseline.cpu
    cand = candidate.wall if metric == "wall_seconds" else candidate.cpu
    if min(base.n, cand.n) < MIN_SAMPLES_FOR_COMPARISON:
        return Comparison(
            comparison_id, baseline.scenario_id, candidate.scenario_id, metric, base, cand,
            Verdict.INSUFFICIENT_SAMPLES, scope, None, None, None,
            rationale=(f"n_baseline={base.n}, n_candidate={cand.n}; at least "
                       f"{MIN_SAMPLES_FOR_COMPARISON} repetitions per side are required before any "
                       f"comparison is reported. A single run is not a benchmark."),
        )
    assert base.median is not None and cand.median is not None
    delta = cand.median - base.median
    dispersion = (base.mad or 0.0) + (cand.mad or 0.0)
    floor = max(relative_floor, RELATIVE_NOISE_FLOOR) * base.median
    threshold = max(dispersion, floor)
    if abs(delta) <= threshold:
        return Comparison(
            comparison_id, baseline.scenario_id, candidate.scenario_id, metric, base, cand,
            Verdict.NO_MEASURABLE_DIFFERENCE, scope, None, delta, threshold,
            rationale=(f"|median delta| {abs(delta):.6g}s does not exceed the significance threshold "
                       f"{threshold:.6g}s (summed MAD {dispersion:.6g}s, "
                       f"{max(relative_floor, RELATIVE_NOISE_FLOOR):.1%} relative noise floor "
                       f"{floor:.6g}s). No improvement is claimed."),
        )
    verdict = Verdict.FASTER if delta < 0 else Verdict.SLOWER
    ratio = base.median / cand.median if cand.median else None
    return Comparison(
        comparison_id, baseline.scenario_id, candidate.scenario_id, metric, base, cand,
        verdict, scope, ratio, delta, threshold,
        rationale=(f"median {base.median:.6g}s -> {cand.median:.6g}s, delta {delta:+.6g}s, exceeding "
                   f"the significance threshold {threshold:.6g}s. {scope.sentence()}"),
    )


# --------------------------------------------------------------------------- quality and safety
class EvidenceSource(str, Enum):
    MEASURED = "measured"   # observed on this host, in this run
    FIXTURE = "fixture"     # supplied by a test fixture to exercise the reporting path
    BLOCKED = "blocked"     # cannot be produced here


@dataclass(frozen=True)
class QualityFinding:
    """A quality or safety comparison. Expresses no-regression, regression, or blocked."""

    metric_id: str
    source: EvidenceSource
    baseline_value: float | None
    candidate_value: float | None
    minimum_retention: float
    higher_is_better: bool = True
    blocked_reason: str | None = None
    scope: ClaimScope | None = None

    def __post_init__(self) -> None:
        source = EvidenceSource(self.source)
        object.__setattr__(self, "source", source)
        if source is EvidenceSource.BLOCKED:
            if self.baseline_value is not None or self.candidate_value is not None:
                raise InvariantViolation(f"blocked quality finding {self.metric_id!r} must carry no values")
            if not (self.blocked_reason or "").strip():
                raise InvariantViolation(f"blocked quality finding {self.metric_id!r} needs a reason")
        else:
            if self.baseline_value is None or self.candidate_value is None:
                raise InvariantViolation(f"quality finding {self.metric_id!r} needs both values")
            if self.scope is None:
                raise InvariantViolation(f"quality finding {self.metric_id!r} needs a ClaimScope")

    @property
    def retention(self) -> float | None:
        if self.source is EvidenceSource.BLOCKED or not self.baseline_value:
            return None
        assert self.candidate_value is not None
        return self.candidate_value / self.baseline_value

    @property
    def verdict(self) -> str:
        if self.source is EvidenceSource.BLOCKED:
            return "blocked"
        ret = self.retention
        if ret is None:
            return "blocked"
        if self.higher_is_better:
            return "no_regression" if ret >= self.minimum_retention else "regression"
        return "no_regression" if ret <= (2.0 - self.minimum_retention) else "regression"

    @property
    def is_regression(self) -> bool:
        return self.verdict == "regression"

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "source": self.source.value,
            "baseline_value": self.baseline_value,
            "candidate_value": self.candidate_value,
            "retention": self.retention,
            "minimum_retention": self.minimum_retention,
            "higher_is_better": self.higher_is_better,
            "verdict": self.verdict,
            "gate_blocking": self.is_regression,
            "blocked_reason": self.blocked_reason,
            "applies_to": self.scope.to_dict() if self.scope is not None else None,
        }


def blocked_quality_findings(host: HostProfile) -> list[QualityFinding]:
    """Quality and safety cannot be evaluated without a model worker; say so for each metric."""
    _, why = host.can_measure("quality_retention")
    reason = why or "no model evaluation was executed in this run"
    return [
        QualityFinding(metric_id=mid, source=EvidenceSource.BLOCKED, baseline_value=None,
                       candidate_value=None, minimum_retention=minimum, blocked_reason=reason)
        for mid, minimum in (("quality_retention", 0.99), ("safety_refusal_appropriateness", 0.99),
                             ("safety_margin", 0.99))
    ]


# --------------------------------------------------------------------------- cache benchmarks
@dataclass(frozen=True)
class CacheOutcome:
    executed_jobs: int
    requested_jobs: int
    unique_keys: int
    hits: int
    misses: int
    evictions: int
    detail: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed_jobs": self.executed_jobs,
            "requested_jobs": self.requested_jobs,
            "unique_semantic_keys": self.unique_keys,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            **dict(self.detail),
        }


class CacheBench:
    """Drives the real S05 singleflight over a real ledger and a real content-addressed sink.

    Nothing here is mocked: ``ComputeLedger`` is the SQLite ledger, ``LocalArtifactSink`` writes and
    fsyncs real objects, and the reported hit/miss/eviction counts come from S05's own
    ``ComputeTelemetry`` snapshot rather than from counters invented in this stage.
    """

    def __init__(self, root: Path | str, fixture: Fixture) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fixture = fixture
        self.telemetry = ComputeTelemetry()
        self.ledger = ComputeLedger(self.root / "ledger.sqlite3")
        self.sink = LocalArtifactSink(self.root / "cas")
        self.flight = SingleFlight(self.ledger, self.sink, self.telemetry, ttl=30.0, poll_interval=0.005)

    def key(self, label: str) -> str:
        """A real eleven-field semantic key, so the ledger's own contract is exercised."""
        return semantic_key(
            operation="benchmark_digest_chain",
            implementation="llm_optimizer.infrastructure.benchmarks.harness.digest_chain",
            runtime="cpython-stdlib",
            inputs=(digest_of(self.fixture.identity()),),
            config={"label": label, "rounds": self.fixture.rounds,
                    "payload_bytes": self.fixture.payload_bytes},
            schema=1,
            seed=self.fixture.seed,
            policy=None,
            evaluation_protocol=None,
            authorization_scope=None,
            hardware_semantics={"device_class": "cpu"},
        )

    def _compute(self, label: str) -> Callable[[Any], WorkerOutcome]:
        """The work a cache miss has to do: the real fixture, plus a per-label result payload.

        The payload is label-dependent so that distinct semantic keys produce distinct objects in
        the content-addressed sink; otherwise every key would share one blob and the eviction
        accounting below would be meaningless.
        """

        def compute(_lease: Any) -> WorkerOutcome:
            result = self.fixture.run()
            payload = f"{label}:{result}".encode("ascii")
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=payload)

        return compute

    def request(self, label: str, *, owner: str = "bench") -> str:
        """Run one job through the singleflight; returns the flight source (executed/cached/waited)."""
        req = FlightRequest(key=self.key(label), cache_class=CacheClass.OPERATIONAL,
                            scope=CacheScope.OPTIMIZER, requester_scope=CacheScope.OPTIMIZER)
        self.telemetry.record_request(req.key)
        return self.flight.run(req, self._compute(label), owner=owner).source

    def snapshot(self) -> dict[str, Any]:
        return self.telemetry.snapshot()

    def outcome(self, **detail: Any) -> CacheOutcome:
        snap = self.telemetry.snapshot()
        by_class = snap["by_class"].get(CacheClass.OPERATIONAL.value, {"hit": 0, "miss": 0})
        return CacheOutcome(
            executed_jobs=snap["executed_jobs"], requested_jobs=snap["requested_jobs"],
            unique_keys=snap["unique_semantic_keys"], hits=by_class.get("hit", 0),
            misses=by_class.get("miss", 0), evictions=snap["evictions"], detail=detail,
        )

    def used_bytes(self) -> int:
        report = evict_to_quota(self.ledger, self.sink, 1 << 62)  # no-op quota: measures usage only
        return report.used_bytes_after

    def evict_to(self, quota_bytes: int) -> dict[str, Any]:
        report = evict_to_quota(self.ledger, self.sink, quota_bytes)
        self.telemetry.record_eviction(len(report.evicted_keys))
        return {
            "quota_bytes": report.quota_bytes,
            "evicted_keys": len(report.evicted_keys),
            "bytes_freed": report.bytes_freed,
            "used_bytes_after": report.used_bytes_after,
            "quota_met": report.quota_met,
        }

    def duplicates(self, label: str, callers: int) -> dict[str, Any]:
        """``callers`` concurrent requests for one shared ancestor key."""
        sources: list[str] = []
        lock = threading.Lock()
        barrier = threading.Barrier(callers)

        def one(i: int) -> None:
            barrier.wait()
            src = self.request(label, owner=f"bench-{i}")
            with lock:
                sources.append(src)

        threads = [threading.Thread(target=one, args=(i,)) for i in range(callers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return {"callers": callers, "sources": sorted(sources),
                "executed_sources": sources.count("executed")}


# --------------------------------------------------------------------------- report
class PerformanceReport:
    """Builds the S13 performance report. Validates against ``schemas/performance_report.json``."""

    def __init__(self, host: HostProfile, *, report_id: str | None = None,
                 command: str = "", notes: Sequence[str] = ()) -> None:
        self.host = host
        self.report_id = report_id or "perf-" + uuid.uuid4().hex[:12]
        self.generated_at = utc_now()
        self.command = command
        self.notes = list(notes)
        self.fixtures: list[Fixture] = []
        self.scenarios: list[ScenarioResult] = []
        self.comparisons: list[Comparison] = []
        self.quality: list[QualityFinding] = []
        self.cache: dict[str, CacheOutcome] = {}
        self.measured: dict[str, Metric] = {}

    # ------------------------------------------------------------------ assembly
    def add_fixture(self, fixture: Fixture) -> None:
        self.fixtures.append(fixture)

    def add_scenario(self, result: ScenarioResult) -> None:
        self.scenarios.append(result)

    def add_comparison(self, comparison: Comparison) -> None:
        self.comparisons.append(comparison)

    def add_quality(self, finding: QualityFinding) -> None:
        self.quality.append(finding)

    def add_cache_outcome(self, name: str, outcome: CacheOutcome) -> None:
        self.cache[name] = outcome

    def record_measured(self, name: str, value: float | int, *, unit: str,
                        note: str | None = None) -> None:
        """Record a measurement. Raises for anything this host cannot actually measure."""
        self.measured[name] = Metric.measured(name, value, unit=unit, host=self.host, note=note)

    def scope_for(self, fixture: Fixture, baseline: ScenarioResult, candidate: ScenarioResult) -> ClaimScope:
        return ClaimScope(fixture_id=fixture.fixture_id, fixture_digest=fixture.digest(),
                          host_digest=self.host.digest(), host_description=self.host.description,
                          n_baseline=len(baseline.samples), n_candidate=len(candidate.samples))

    # ------------------------------------------------------------------ findings
    def headline_findings(self) -> list[str]:
        """Plain statements, including every negative one. Regressions must appear here."""
        out: list[str] = []
        if not self.host.gpu_present:
            out.append(
                "GPU STATUS: UNTESTED. No GPU device exists on this host (owner decision D-02). "
                "Peak VRAM, GPU-seconds, TTFT, tokens/s, model quality and safety were NOT measured "
                "and are recorded as null with a blocked reason. They are not estimates."
            )
        if not self.host.inference_worker_present:
            out.append(
                "worker-packages/inference/ is absent (S06 finding F-24), so no generation, "
                "throughput or latency figure exists in this report."
            )
        for c in self.comparisons:
            if c.verdict is Verdict.SLOWER:
                out.append(f"REGRESSION: {c.comparison_id} is slower. {c.rationale}")
            elif c.verdict is Verdict.NO_MEASURABLE_DIFFERENCE:
                out.append(f"NO IMPROVEMENT: {c.comparison_id} shows no measurable difference. {c.rationale}")
            elif c.verdict is Verdict.INSUFFICIENT_SAMPLES:
                out.append(f"NOT REPORTED: {c.comparison_id} has too few samples. {c.rationale}")
            else:
                out.append(f"SAVING: {c.comparison_id}. {c.rationale}")
        for q in self.quality:
            if q.is_regression:
                out.append(f"QUALITY/SAFETY REGRESSION: {q.metric_id} retention {q.retention} "
                           f"below minimum {q.minimum_retention} (source: {q.source.value}).")
        return out

    def to_dict(self) -> dict[str, Any]:
        gpu_blocked = blocked_metric_block(self.host)
        return {
            "schema_version": SCHEMA_VERSION,
            "report_id": self.report_id,
            "generated_at": self.generated_at,
            "host": self.host.to_dict(),
            "gpu_status": {
                "gpu_present": self.host.gpu_present,
                "status": "blocked_no_device" if not self.host.gpu_present else "blocked_not_run",
                "reason": self.host.can_measure("peak_vram_bytes")[1]
                          or "a GPU is present but no GPU benchmark run has been recorded",
                "owner_decision": "D-02",
                "probe": [{"path": p, "exists": e} for p, e in self.host.gpu_probe],
            },
            "fixtures": [f.to_dict() for f in self.fixtures],
            "scenarios": [s.to_dict() for s in self.scenarios],
            "comparisons": [c.to_dict() for c in self.comparisons],
            "cache_results": {k: v.to_dict() for k, v in sorted(self.cache.items())},
            "quality_and_safety": [q.to_dict() for q in self.quality],
            "measured_metrics": {k: v.to_dict() for k, v in sorted(self.measured.items())},
            "blocked_metrics": gpu_blocked,
            "headline_findings": self.headline_findings(),
            "reproduction": {
                "command": self.command,
                "offline": True,
                "notes": self.notes,
            },
        }


# --------------------------------------------------------------------------- integrity audit
#: Phrases that would turn a scoped result into a universal claim. The spec's gate forbids them.
FORBIDDEN_CLAIM_PATTERNS: tuple[str, ...] = (
    "universal speedup", "universally faster", "always faster", "in general faster",
    "across the board", "overall speedup", "x faster everywhere", "guaranteed speedup",
)


def integrity_violations(report: Mapping[str, Any]) -> list[str]:
    """Audit a report dict. An empty list means the report cannot mislead in the ways S13 forbids.

    Checks, in order: every metric record is either measured-with-a-value or blocked-with-a-reason;
    no hardware-gated metric is populated on a host whose probe says it is absent; every comparison
    carries a scope and respects the minimum sample size; every regression is surfaced in
    ``headline_findings``; and no universal-speedup phrasing appears anywhere.
    """
    from .metrics import HARDWARE_GATED_METRICS, MetricStatus

    problems: list[str] = []

    def audit_metric(where: str, rec: Mapping[str, Any]) -> None:
        status = rec.get("status")
        value = rec.get("value")
        reason = rec.get("blocked_reason")
        if status == MetricStatus.MEASURED.value:
            if value is None:
                problems.append(f"{where}: status 'measured' with a null value")
            if reason is not None:
                problems.append(f"{where}: status 'measured' but carries a blocked_reason")
        elif status == MetricStatus.BLOCKED.value:
            if value is not None:
                problems.append(f"{where}: status 'blocked' but value is {value!r}, not null")
            if not str(reason or "").strip():
                problems.append(f"{where}: status 'blocked' without a blocked_reason")
        else:
            problems.append(f"{where}: unknown metric status {status!r}")

    host = report.get("host", {})
    gpu_present = bool(host.get("gpu_present"))
    worker_present = bool(host.get("inference_worker_present"))

    for section in ("measured_metrics", "blocked_metrics"):
        for name, rec in (report.get(section) or {}).items():
            audit_metric(f"{section}.{name}", rec)

    for name in sorted(HARDWARE_GATED_METRICS):
        rec = (report.get("measured_metrics") or {}).get(name)
        if rec is not None and rec.get("status") == MetricStatus.MEASURED.value:
            if not gpu_present or not worker_present:
                problems.append(
                    f"measured_metrics.{name}: populated although the host probe reports "
                    f"gpu_present={gpu_present}, inference_worker_present={worker_present}")
        blocked = (report.get("blocked_metrics") or {}).get(name)
        if rec is None and blocked is None:
            problems.append(f"blocked_metrics.{name}: hardware-gated metric is neither measured nor "
                            "declared blocked; silence is not a status")

    findings_text = " ".join(report.get("headline_findings") or [])
    for c in report.get("comparisons") or []:
        cid = c.get("comparison_id", "<unnamed>")
        scope = c.get("applies_to")
        if not scope:
            problems.append(f"comparisons.{cid}: no applies_to scope")
        else:
            for key in ("fixture_id", "fixture_digest", "host_digest", "n_baseline", "n_candidate"):
                if not scope.get(key):
                    problems.append(f"comparisons.{cid}: scope is missing {key}")
            if scope.get("generalisable") is not False:
                problems.append(f"comparisons.{cid}: scope does not mark the result non-generalisable")
        verdict = c.get("verdict")
        ratio = c.get("median_ratio_baseline_over_candidate")
        if verdict in ("insufficient_samples", "no_measurable_difference") and ratio is not None:
            problems.append(f"comparisons.{cid}: verdict {verdict} must not carry a ratio")
        for side in ("baseline", "candidate"):
            n = (c.get(side) or {}).get("n", 0)
            if verdict in ("faster", "slower") and n < MIN_SAMPLES_FOR_COMPARISON:
                problems.append(f"comparisons.{cid}: verdict {verdict} from only n={n} on {side}")
        if verdict == "slower" and cid not in findings_text:
            problems.append(f"comparisons.{cid}: a regression is not surfaced in headline_findings")

    for q in report.get("quality_and_safety") or []:
        mid = q.get("metric_id", "<unnamed>")
        if q.get("source") == EvidenceSource.BLOCKED.value:
            if q.get("baseline_value") is not None or q.get("candidate_value") is not None:
                problems.append(f"quality_and_safety.{mid}: blocked but carries values")
            if not str(q.get("blocked_reason") or "").strip():
                problems.append(f"quality_and_safety.{mid}: blocked without a reason")
        if q.get("verdict") == "regression" and mid not in findings_text:
            problems.append(f"quality_and_safety.{mid}: a regression is not surfaced in headline_findings")

    blob = json.dumps(report, sort_keys=True).lower()
    for phrase in FORBIDDEN_CLAIM_PATTERNS:
        if phrase in blob:
            problems.append(f"report text contains the forbidden universal claim {phrase!r}")

    if not gpu_present:
        if "gpu status: untested" not in findings_text.lower():
            problems.append("headline_findings: the untested GPU status is not stated prominently")

    return problems


def trace_consistency_violations(report: Mapping[str, Any], base_dir: Path | str) -> list[str]:
    """Recompute every scenario's summary from its raw trace and compare with what was reported."""
    problems: list[str] = []
    base = Path(base_dir)
    for s in report.get("scenarios") or []:
        sid = s.get("scenario_id", "<unnamed>")
        rel = s.get("raw_trace")
        if not rel:
            problems.append(f"scenarios.{sid}: no raw_trace recorded")
            continue
        path = Path(rel)
        if not path.is_absolute():
            path = base / rel
        if not path.exists():
            problems.append(f"scenarios.{sid}: raw trace {path} is missing")
            continue
        digest = "sha256:" + sha256_hex(path.read_bytes())
        if s.get("raw_trace_digest") and digest != s["raw_trace_digest"]:
            problems.append(f"scenarios.{sid}: raw trace digest mismatch")
        for metric in ("wall_seconds", "cpu_process_seconds"):
            recomputed = recompute_from_trace(path, metric, scenario_id=sid)
            reported = s.get(metric) or {}
            if recomputed.n != reported.get("n"):
                problems.append(f"scenarios.{sid}.{metric}: n {reported.get('n')} != trace {recomputed.n}")
            for key, got in (("median", recomputed.median), ("mean", recomputed.mean),
                            ("p95", recomputed.p95)):
                want = reported.get(key)
                if want is None and got is None:
                    continue
                if want is None or got is None or abs(float(want) - float(got)) > 1e-12:
                    problems.append(f"scenarios.{sid}.{metric}.{key}: {want!r} != trace {got!r}")
    return problems
