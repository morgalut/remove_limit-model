"""Local singleflight over the SQLite compute ledger (spec section 10 execution guarantees).

Exactly one caller per semantic key executes; concurrent callers (threads or processes sharing the
ledger file) poll the ledger record, never the GPU, and receive the winner's verified result.
Order of operations for the winner: execute -> publish bytes atomically -> verify hash -> commit
success under the fencing token. A failed or partial result is never published or returned as a
hit. Only transient ``ReasonCode``s (OOM, TIMEOUT) are retried, each as a new attempt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

from ...domain.errors import ReasonCode, is_retryable
from ...domain.job import CacheClass, CacheScope, ComputeFailed, LedgerStatus, StaleLeaseError
from ...ports.cache import ArtifactSink
from ...ports.lease import Lease
from ...ports.worker import WorkerOutcome
from .leases import LeaseKeeper
from .ledger import ComputeLedger
from .telemetry import ComputeTelemetry

FlightSource = Literal["executed", "cached", "waited"]


@dataclass(frozen=True)
class FlightRequest:
    key: str
    cache_class: CacheClass
    scope: CacheScope = CacheScope.OPTIMIZER
    requester_scope: CacheScope = CacheScope.OPTIMIZER


@dataclass(frozen=True)
class FlightResult:
    key: str
    digest: str
    size: int
    source: FlightSource      # executed by this caller / cache hit / obtained after waiting on another worker
    attempts_by_caller: int   # executions this caller performed (0 for hits)
    wait_seconds: float
    fencing_token: int | None


class SingleFlight:
    def __init__(self, ledger: ComputeLedger, sink: ArtifactSink, telemetry: ComputeTelemetry | None = None, *,
                 ttl: float = 30.0, poll_interval: float = 0.02, max_attempts: int = 3,
                 wait_timeout: float = 3600.0, heartbeat: bool = True,
                 sleep: Callable[[float], None] = time.sleep, monotonic: Callable[[], float] = time.monotonic) -> None:
        self.ledger = ledger
        self.sink = sink
        self.telemetry = telemetry or ComputeTelemetry()
        self.ttl = ttl
        self.poll_interval = poll_interval
        self.max_attempts = max_attempts
        self.wait_timeout = wait_timeout
        self.heartbeat = heartbeat
        self._sleep = sleep
        self._monotonic = monotonic

    def _wait_for_change(self, req: FlightRequest) -> float:
        """Poll the ledger record until it is no longer a live running lease. Returns seconds waited."""
        start = self._monotonic()
        while True:
            e = self.ledger.peek(req.key, req.requester_scope)
            if e is None or e.status is not LedgerStatus.RUNNING:
                break
            if e.lease_expires_at is None or e.lease_expires_at <= self.ledger.now():
                break  # expired: go reclaim
            if self._monotonic() - start > self.wait_timeout:
                raise ComputeFailed(req.key, ReasonCode.TIMEOUT, "waiting for singleflight winner timed out")
            self._sleep(self.poll_interval)
        return self._monotonic() - start

    def run(self, req: FlightRequest, compute: Callable[[Lease], WorkerOutcome], *, owner: str) -> FlightResult:
        waited = 0.0
        saw_wait = False
        executed = 0
        while True:
            claim = self.ledger.claim(req.key, owner=owner, cache_class=req.cache_class, scope=req.scope,
                                      requester_scope=req.requester_scope, ttl=self.ttl,
                                      max_attempts=self.max_attempts)
            if claim.kind == "hit":
                assert claim.digest is not None
                if not self.sink.verify(claim.digest):
                    # Corrupt or missing bytes: never served. Invalidate and recompute as a new attempt.
                    self.ledger.mark_corrupt(req.key, claim.digest, "hash verification failed on reuse")
                    self.telemetry.record_stale(req.cache_class)
                    continue
                self.telemetry.record_hit(req.cache_class, claim.size or 0)
                return FlightResult(req.key, claim.digest, claim.size or 0, "waited" if saw_wait else "cached",
                                    executed, waited, None)
            if claim.kind == "failed":
                raise ComputeFailed(req.key, claim.reason or ReasonCode.FAILED_TEST, "non-retryable or attempts exhausted")
            if claim.kind == "wait":
                saw_wait = True
                w = self._wait_for_change(req)
                waited += w
                self.telemetry.record_wait(w)
                continue

            # kind == "won"
            lease = claim.lease
            assert lease is not None
            if claim.reclaimed:
                self.telemetry.record_stale(req.cache_class)
            else:
                self.telemetry.record_miss(req.cache_class)
            executed += 1
            with LeaseKeeper(self.ledger, lease, self.ttl, enabled=self.heartbeat):
                try:
                    outcome = compute(lease)
                except Exception as exc:  # unexpected worker crash: recorded as non-retryable failure
                    self._fail(lease, ReasonCode.FAILED_TEST, f"worker raised {type(exc).__name__}")
                    raise ComputeFailed(req.key, ReasonCode.FAILED_TEST, repr(exc)) from exc
                if outcome.reason_code is not ReasonCode.OK:
                    if not self._fail(lease, outcome.reason_code, "worker reported failure"):
                        continue  # our lease was superseded; follow the current holder
                    if is_retryable(outcome.reason_code):
                        continue  # new attempt under the same key (ledger enforces max_attempts)
                    raise ComputeFailed(req.key, outcome.reason_code)
                assert outcome.payload is not None
                published = self.sink.publish(outcome.payload)
                if not self.sink.verify(published.digest):
                    self._fail(lease, ReasonCode.INTEGRITY_ERROR, "published bytes failed verification")
                    raise ComputeFailed(req.key, ReasonCode.INTEGRITY_ERROR)
                try:
                    self.ledger.commit_success(lease, published.digest, published.size)
                except StaleLeaseError:
                    self.telemetry.record_stale_commit()
                    continue  # stale worker: result not recorded; obtain the current holder's result
            self.telemetry.record_execution(published.bytes_written)
            return FlightResult(req.key, published.digest, published.size, "executed", executed, waited, lease.token)

    def _fail(self, lease: Lease, reason: ReasonCode, detail: str) -> bool:
        try:
            self.ledger.commit_failure(lease, reason, detail)
            return True
        except StaleLeaseError:
            self.telemetry.record_stale_commit()
            return False
