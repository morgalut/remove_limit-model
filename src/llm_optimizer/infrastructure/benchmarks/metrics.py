"""Measurement primitives for the S13 benchmark harness (spec section 18, R-03).

Stdlib only (ADR-001/ADR-008): ``time.monotonic``, ``time.process_time``, ``resource``,
``statistics`` and procfs. No numpy, no pytest-benchmark, no network.

The single most important property of this module is that **a metric that was not measured can
never look like a metric that measured zero**. Every number leaving the harness is a
:class:`Metric`, which is either

* ``status == "measured"``: ``value`` is not ``None`` and ``blocked_reason`` is ``None``; or
* ``status == "blocked"``: ``value`` **is** ``None`` and ``blocked_reason`` is a non-empty string
  naming what is missing.

Both are enforced in ``__post_init__``, so a half-populated record is unconstructable rather than
merely discouraged. On top of that, :meth:`Metric.measured` refuses outright to populate a metric
whose name is registered as needing hardware or a worker that :class:`HostProfile` says is absent.
On this host (owner decision D-02: no GPU) that makes peak VRAM, GPU-seconds, TTFT and tokens/s
*structurally* unpopulatable, not merely unpopulated.
"""

from __future__ import annotations

import os
import platform
import resource
import statistics
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ...domain.canonical import digest_of
from ...domain.errors import InvariantViolation
from ..compute.telemetry import percentile  # S05's nearest-rank percentile; not a second copy

# --------------------------------------------------------------------------- sample-size policy
# A single run is not a benchmark. These are the minimum sample sizes the harness will summarise
# and compare at; below them it reports an explicit "insufficient samples" status and no number.
MIN_SAMPLES_FOR_SUMMARY = 3
MIN_SAMPLES_FOR_COMPARISON = 5

# Relative noise floor for a timing comparison. Differences at or below this fraction of the
# baseline median are reported as "no measurable difference" even when the dispersion test passes:
# process scheduling and timer granularity on a shared desktop host are not finer than this.
RELATIVE_NOISE_FLOOR = 0.05


# --------------------------------------------------------------------------- metric registries
class MetricStatus(str, Enum):
    MEASURED = "measured"
    BLOCKED = "blocked"


#: Metrics that require a physical accelerator. Nothing can produce these on a CPU-only host.
GPU_REQUIRED_METRICS: frozenset[str] = frozenset({
    "peak_vram_bytes",
    "vram_reserved_bytes",
    "kv_cache_vram_bytes",
    "gpu_seconds",
    "gpu_utilization_fraction",
    "gpu_memory_bandwidth_bytes_per_second",
})

#: Metrics that require a real inference/training worker loading real weights. ``worker-packages/
#: inference/`` does not exist in this tree (S06 finding F-24), so these are blocked here too.
MODEL_REQUIRED_METRICS: frozenset[str] = frozenset({
    "ttft_seconds",
    "tokens_per_second",
    "prefill_tokens_per_second",
    "decode_tokens_per_second",
    "generated_token_count",
    "quality_retention",
    "safety_refusal_rate",
    "safety_margin",
})

#: Every metric this stage knows it cannot measure without hardware or a worker.
HARDWARE_GATED_METRICS: frozenset[str] = GPU_REQUIRED_METRICS | MODEL_REQUIRED_METRICS


def requirements_for(name: str) -> tuple[str, ...]:
    """What a hardware-gated metric needs before it could ever be measured."""
    needs: list[str] = []
    if name in GPU_REQUIRED_METRICS:
        needs.append("gpu_device")
    if name in MODEL_REQUIRED_METRICS:
        needs.append("inference_worker")
        needs.append("model_weights")
    return tuple(needs)


# --------------------------------------------------------------------------- host profile
#: Paths stat'ed to decide whether an accelerator exists. Checked, never assumed; no subprocess.
GPU_PROBE_PATHS: tuple[str, ...] = (
    "/dev/nvidia0",
    "/dev/nvidiactl",
    "/proc/driver/nvidia/version",
    "/dev/kfd",
    "/sys/class/kfd",
)


@dataclass(frozen=True)
class HostProfile:
    """What this host actually is, with the probe evidence that led to each conclusion.

    ``gpu_present`` is never an assumption: ``gpu_probe`` records every path that was stat'ed and
    whether it existed, so a reviewer can re-run the same check. No subprocess (``nvidia-smi``) and
    no network is used.
    """

    platform_system: str
    platform_release: str
    machine: str
    python_version: str
    cpu_count: int | None
    cpu_affinity_count: int | None
    page_size: int
    gpu_present: bool
    gpu_probe: tuple[tuple[str, bool], ...]
    inference_worker_present: bool
    procfs_io_available: bool
    description: str

    @classmethod
    def probe(cls, repo_root: Path | str | None = None) -> "HostProfile":
        probe = tuple((p, Path(p).exists()) for p in GPU_PROBE_PATHS)
        gpu_present = any(exists for _p, exists in probe)
        root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[4]
        try:
            affinity: int | None = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            affinity = None
        return cls(
            platform_system=platform.system(),
            platform_release=platform.release(),
            machine=platform.machine(),
            python_version=platform.python_version(),
            cpu_count=os.cpu_count(),
            cpu_affinity_count=affinity,
            page_size=resource.getpagesize(),
            gpu_present=gpu_present,
            gpu_probe=probe,
            inference_worker_present=(root / "worker-packages" / "inference").is_dir(),
            procfs_io_available=Path("/proc/self/io").exists(),
            description=(
                f"{platform.system()} {platform.release()} {platform.machine()}, "
                f"CPython {platform.python_version()}, "
                f"{os.cpu_count()} logical CPU(s), "
                f"gpu_present={gpu_present}"
            ),
        )

    def can_measure(self, name: str) -> tuple[bool, str]:
        """Whether ``name`` is measurable here, and if not, exactly why not."""
        if name in GPU_REQUIRED_METRICS and not self.gpu_present:
            checked = ", ".join(p for p, _ in self.gpu_probe)
            return False, (
                f"no GPU device on this host (owner decision D-02); probed and found absent: {checked}"
            )
        if name in MODEL_REQUIRED_METRICS:
            if not self.gpu_present:
                return False, (
                    "no GPU device on this host (owner decision D-02), so no inference run can "
                    "produce this figure"
                )
            if not self.inference_worker_present:
                return False, (
                    "worker-packages/inference/ does not exist in this tree (S06 finding F-24), so "
                    "no real generation was ever executed"
                )
        return True, ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform_system": self.platform_system,
            "platform_release": self.platform_release,
            "machine": self.machine,
            "python_version": self.python_version,
            "cpu_count": self.cpu_count,
            "cpu_affinity_count": self.cpu_affinity_count,
            "page_size": self.page_size,
            "gpu_present": self.gpu_present,
            "gpu_probe": [{"path": p, "exists": e} for p, e in self.gpu_probe],
            "inference_worker_present": self.inference_worker_present,
            "procfs_io_available": self.procfs_io_available,
            "description": self.description,
        }

    def digest(self) -> str:
        return digest_of(self.to_dict())


# --------------------------------------------------------------------------- metric record
@dataclass(frozen=True)
class Metric:
    """One reported figure: measured with a value, or blocked with a reason. Never both, never neither."""

    name: str
    status: MetricStatus
    value: float | int | None = None
    unit: str | None = None
    blocked_reason: str | None = None
    requires: tuple[str, ...] = ()
    note: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise InvariantViolation("a metric must be named")
        status = MetricStatus(self.status)
        object.__setattr__(self, "status", status)
        if status is MetricStatus.MEASURED:
            if self.value is None:
                raise InvariantViolation(f"measured metric {self.name!r} has no value")
            if self.blocked_reason is not None:
                raise InvariantViolation(f"measured metric {self.name!r} must not carry a blocked_reason")
        else:
            if self.value is not None:
                raise InvariantViolation(
                    f"blocked metric {self.name!r} must have value null, got {self.value!r}; "
                    "a blocked metric is never an estimate"
                )
            if not (self.blocked_reason or "").strip():
                raise InvariantViolation(f"blocked metric {self.name!r} must say why it is blocked")
        object.__setattr__(self, "requires", tuple(self.requires))

    @classmethod
    def measured(cls, name: str, value: float | int, *, unit: str, host: HostProfile,
                 note: str | None = None) -> "Metric":
        """Record a measurement. Refuses outright for a metric this host cannot produce."""
        ok, why = host.can_measure(name)
        if not ok:
            raise InvariantViolation(
                f"refusing to populate {name!r} with {value!r}: {why}. "
                "Use Metric.blocked() - this stage never estimates, extrapolates or copies a figure "
                "it did not observe."
            )
        return cls(name=name, status=MetricStatus.MEASURED, value=value, unit=unit, note=note)

    @classmethod
    def blocked(cls, name: str, reason: str, *, unit: str | None = None,
                requires: Sequence[str] | None = None) -> "Metric":
        return cls(name=name, status=MetricStatus.BLOCKED, value=None, unit=unit,
                   blocked_reason=reason,
                   requires=tuple(requires) if requires is not None else requirements_for(name))

    @classmethod
    def for_host(cls, name: str, host: HostProfile, *, unit: str | None = None) -> "Metric":
        """A blocked record for a hardware-gated metric, with this host's own probe as the reason."""
        ok, why = host.can_measure(name)
        if ok:
            raise InvariantViolation(f"{name!r} is measurable on this host; measure it instead of blocking it")
        return cls.blocked(name, why, unit=unit)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "value": self.value,
            "unit": self.unit,
            "blocked_reason": self.blocked_reason,
            "requires": list(self.requires),
            "note": self.note,
        }


def blocked_metric_block(host: HostProfile, names: Sequence[str] | None = None) -> dict[str, Any]:
    """Every hardware-gated metric, each as an explicit blocked record for ``host``."""
    chosen = sorted(names) if names is not None else sorted(HARDWARE_GATED_METRICS)
    return {n: Metric.for_host(n, host).to_dict() for n in chosen}


# --------------------------------------------------------------------------- timing statistics
@dataclass(frozen=True)
class TimingStats:
    """Dispersion is mandatory: no timing is ever reported as a bare mean.

    ``sufficient`` is false below :data:`MIN_SAMPLES_FOR_SUMMARY`; consumers must treat an
    insufficient sample as no result rather than as a weak one.
    """

    n: int
    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None
    stdev: float | None
    mad: float | None          # median absolute deviation: robust, no distribution assumption
    p95: float | None
    coefficient_of_variation: float | None
    sufficient: bool
    unit: str = "seconds"

    @classmethod
    def from_samples(cls, values: Sequence[float], *, unit: str = "seconds") -> "TimingStats":
        vals = [float(v) for v in values]
        n = len(vals)
        if n == 0:
            return cls(0, None, None, None, None, None, None, None, None, False, unit)
        med = statistics.median(vals)
        mean = statistics.fmean(vals)
        sd = statistics.stdev(vals) if n >= 2 else None
        mad = statistics.median([abs(v - med) for v in vals])
        cv = (sd / mean) if (sd is not None and mean) else None
        return cls(
            n=n, minimum=min(vals), maximum=max(vals), mean=mean, median=med, stdev=sd,
            mad=mad, p95=percentile(vals, 95), coefficient_of_variation=cv,
            sufficient=n >= MIN_SAMPLES_FOR_SUMMARY, unit=unit,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "unit": self.unit,
            "sufficient_samples": self.sufficient,
            "min": self.minimum,
            "max": self.maximum,
            "mean": self.mean,
            "median": self.median,
            "stdev": self.stdev,
            "mad": self.mad,
            "p95": self.p95,
            "coefficient_of_variation": self.coefficient_of_variation,
            "minimum_samples_required": MIN_SAMPLES_FOR_SUMMARY,
        }


# --------------------------------------------------------------------------- process counters
def read_procfs_io() -> dict[str, int] | None:
    """``/proc/self/io`` as integers, or ``None`` where procfs is unavailable."""
    try:
        text = Path("/proc/self/io").read_text(encoding="utf-8")
    except OSError:
        return None
    out: dict[str, int] = {}
    for line in text.splitlines():
        key, _, raw = line.partition(":")
        try:
            out[key.strip()] = int(raw.strip())
        except ValueError:
            continue
    return out or None


def peak_host_rss_bytes() -> int:
    """Process high-water-mark RSS in bytes.

    This is cumulative for the whole process and never decreases, so it is reported as a process
    figure with that caveat attached - it is **not** a per-scenario peak.
    """
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except (OSError, IndexError, ValueError):
        pass
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss * 1024 if sys.platform.startswith("linux") else maxrss


PEAK_RSS_NOTE = (
    "process high-water mark (VmHWM): cumulative for the whole interpreter and monotonically "
    "non-decreasing, so it is not attributable to a single scenario"
)


@dataclass(frozen=True)
class Sample:
    """One repetition's raw observation. Everything summarised later is derived from these."""

    index: int
    wall_seconds: float
    cpu_process_seconds: float
    io_read_bytes: int | None
    io_write_bytes: int | None
    io_read_syscalls: int | None
    io_write_syscalls: int | None
    peak_rss_bytes_cumulative: int
    extras: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "index": self.index,
            "wall_seconds": self.wall_seconds,
            "cpu_process_seconds": self.cpu_process_seconds,
            "io_read_bytes": self.io_read_bytes,
            "io_write_bytes": self.io_write_bytes,
            "io_read_syscalls": self.io_read_syscalls,
            "io_write_syscalls": self.io_write_syscalls,
            "peak_rss_bytes_cumulative": self.peak_rss_bytes_cumulative,
            "peak_rss_note": PEAK_RSS_NOTE,
        }
        d.update({k: v for k, v in self.extras.items()})
        return d


def measure_once(index: int, work: Callable[[], Mapping[str, Any] | None]) -> Sample:
    """Run ``work`` once and record what this host can actually observe about it."""
    io_before = read_procfs_io()
    cpu0 = time.process_time()
    t0 = time.monotonic()
    extras = work() or {}
    wall = time.monotonic() - t0
    cpu = time.process_time() - cpu0
    io_after = read_procfs_io()

    def delta(key: str) -> int | None:
        if io_before is None or io_after is None:
            return None
        if key not in io_before or key not in io_after:
            return None
        return io_after[key] - io_before[key]

    return Sample(
        index=index,
        wall_seconds=wall,
        cpu_process_seconds=cpu,
        io_read_bytes=delta("read_bytes"),
        io_write_bytes=delta("write_bytes"),
        io_read_syscalls=delta("syscr"),
        io_write_syscalls=delta("syscw"),
        peak_rss_bytes_cumulative=peak_host_rss_bytes(),
        extras=dict(extras),
    )
