"""Cache and execution telemetry (spec section 10 instrumentation). Thread-safe, in-process."""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from typing import Any

from ...domain.job import CacheClass


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile; ``None`` for an empty sample."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100.0 * len(ordered)))
    return ordered[rank - 1]


class ComputeTelemetry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requested_jobs = 0
        self.unique_keys: set[str] = set()
        self.executed_jobs = 0
        self.uncached_executions = 0
        self.skipped_steps = 0
        self.failed_steps = 0
        self.stale_commits_rejected = 0
        self.bytes_written = 0
        self.bytes_read = 0
        self.evictions = 0
        self.waits: list[float] = []
        self._by_class: dict[str, dict[str, int]] = defaultdict(lambda: {"hit": 0, "miss": 0, "stale": 0})

    def record_request(self, key: str) -> None:
        with self._lock:
            self.requested_jobs += 1
            self.unique_keys.add(key)

    def record_hit(self, cls: CacheClass, bytes_read: int = 0) -> None:
        with self._lock:
            self._by_class[CacheClass(cls).value]["hit"] += 1
            self.bytes_read += bytes_read

    def record_miss(self, cls: CacheClass) -> None:
        with self._lock:
            self._by_class[CacheClass(cls).value]["miss"] += 1

    def record_stale(self, cls: CacheClass) -> None:
        with self._lock:
            self._by_class[CacheClass(cls).value]["stale"] += 1

    def record_execution(self, bytes_written: int, *, cached_path: bool = True) -> None:
        with self._lock:
            self.executed_jobs += 1
            if not cached_path:
                self.uncached_executions += 1
            self.bytes_written += bytes_written

    def record_wait(self, seconds: float) -> None:
        with self._lock:
            self.waits.append(seconds)

    def record_stale_commit(self) -> None:
        with self._lock:
            self.stale_commits_rejected += 1

    def record_skip(self) -> None:
        with self._lock:
            self.skipped_steps += 1

    def record_failure(self) -> None:
        with self._lock:
            self.failed_steps += 1

    def record_eviction(self, count: int) -> None:
        with self._lock:
            self.evictions += count

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            requested = self.requested_jobs
            unique = len(self.unique_keys)
            by_class = {k: dict(v) for k, v in sorted(self._by_class.items())}
            for v in by_class.values():
                lookups = v["hit"] + v["miss"] + v["stale"]
                v["hit_rate"] = (v["hit"] / lookups) if lookups else None
            return {
                "requested_jobs": requested,
                "unique_semantic_keys": unique,
                "executed_jobs": self.executed_jobs,
                "uncached_executions": self.uncached_executions,
                "executed_over_requested": (self.executed_jobs / requested) if requested else None,
                "semantic_duplicates": requested - unique,
                "semantic_duplicate_rate": ((requested - unique) / requested) if requested else None,
                "by_class": by_class,
                "skipped_steps": self.skipped_steps,
                "failed_steps": self.failed_steps,
                "stale_commits_rejected": self.stale_commits_rejected,
                "bytes_written": self.bytes_written,
                "bytes_read": self.bytes_read,
                "evictions": self.evictions,
                "wait_count": len(self.waits),
                "wait_p50_seconds": percentile(self.waits, 50),
                "wait_p95_seconds": percentile(self.waits, 95),
            }
