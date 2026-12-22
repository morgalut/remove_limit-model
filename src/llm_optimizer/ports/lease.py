"""Port for the local singleflight ledger: unique claim, fenced leases, heartbeats (stage S05)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from ..domain.errors import ReasonCode
from ..domain.job import CacheClass, CacheScope, LedgerStatus

ClaimKind = Literal["won", "hit", "wait", "failed"]


@dataclass(frozen=True)
class Lease:
    key: str
    token: int          # fencing token, strictly increasing per key
    owner: str
    attempt: int        # 1-based attempt number under this key
    expires_at: float


@dataclass(frozen=True)
class ClaimResult:
    kind: ClaimKind
    key: str
    lease: Lease | None = None          # kind == "won"
    digest: str | None = None           # kind == "hit"
    size: int | None = None
    holder: str | None = None           # kind == "wait": current lease owner
    reason: ReasonCode | None = None    # kind == "failed"
    reclaimed: bool = False             # won by reclaiming an expired lease
    attempt: int | None = None


@dataclass(frozen=True)
class EntryView:
    key: str
    cache_class: CacheClass
    scope: CacheScope
    status: LedgerStatus
    fencing_token: int
    lease_owner: str | None
    lease_expires_at: float | None
    attempts: int
    last_reason: str | None
    result_digest: str | None
    result_size: int | None
    pinned: bool
    last_access: float | None


@runtime_checkable
class LeaseLedgerPort(Protocol):
    def claim(self, key: str, *, owner: str, cache_class: CacheClass, scope: CacheScope,
              requester_scope: CacheScope, ttl: float, max_attempts: int) -> ClaimResult: ...
    def heartbeat(self, lease: Lease, ttl: float) -> bool: ...
    def commit_success(self, lease: Lease, digest: str, size: int) -> None: ...
    def commit_failure(self, lease: Lease, reason: ReasonCode, detail: str = "") -> None: ...
    def peek(self, key: str, requester_scope: CacheScope) -> EntryView | None: ...
    def mark_corrupt(self, key: str, digest: str, detail: str = "") -> bool: ...
