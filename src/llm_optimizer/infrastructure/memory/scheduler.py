"""Admission control and resource leases over SQLite (spec section 09, stage S06; ADR-004).

Admission is a single ``BEGIN IMMEDIATE`` transaction over the ``resource_leases`` table, so two
concurrent admissions cannot both fit into the same free space. A lease has a TTL and a heartbeat;
an expired lease is reclaimed, and a holder whose lease was reclaimed can no longer release or
heartbeat it. Nothing here touches a real device: the device inventory is injected, which is what
lets the no-overcommit rule be tested exhaustively on a host with no GPU.

Fail-closed rules:
* a request whose estimate source is UNKNOWN is never admitted;
* a request larger than the policy's per-request cap is never admitted, even on an idle device;
* a training request takes its GPU exclusively, and cannot be admitted while any other lease holds it;
* no device is ever committed beyond ``total_bytes * (1 - headroom_fraction)``.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from ...domain.errors import DomainError, InvariantViolation
from ...domain.resources import (
    DEFAULT_POLICIES,
    AdmissionDecision,
    Device,
    DeviceKind,
    EstimateSource,
    GpuValidationStatus,
    MemoryPolicy,
    Placement,
    ResourceRequest,
    WorkloadClass,
)
from ..persistence.sqlite import connect, utc_now, write_transaction

EXCLUSIVE_MARKER = "exclusive"


class SchedulerError(DomainError):
    """A lease operation was refused (expired, unknown, or already released)."""


@dataclass(frozen=True)
class ResourceLease:
    lease_id: str
    holder: str
    resource: str
    amount: int
    expires_at: float
    workload: WorkloadClass
    exclusive: bool = False


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class ResourceScheduler:
    """Implements admission and leasing for one host."""

    def __init__(self, db_path: Path | str, devices: Iterable[Device], *,
                 policies: Mapping[WorkloadClass, MemoryPolicy] | None = None,
                 clock: Callable[[], float] | None = None, conn: sqlite3.Connection | None = None,
                 migrations_dir: Path | None = None) -> None:
        import time as _time

        self.clock = clock or _time.time
        self.devices: dict[str, Device] = {}
        for d in devices:
            if d.device_id in self.devices:
                raise InvariantViolation(f"duplicate device_id {d.device_id!r}")
            self.devices[d.device_id] = d
        self.policies = dict(policies or DEFAULT_POLICIES)
        if conn is not None:
            self.conn = conn
        else:
            from ..persistence.migrations import migrate

            self.conn = connect(Path(db_path))
            migrate(self.conn, Path(db_path), migrations_dir=migrations_dir)
        self._measured_peaks: dict[str, dict[str, int]] = {}

    # ------------------------------------------------------------------ queries
    def policy_for(self, workload: WorkloadClass) -> MemoryPolicy:
        policy = self.policies.get(WorkloadClass(workload))
        if policy is None:
            raise InvariantViolation(f"no memory policy for workload {workload!r}")
        return policy

    def _active_rows(self, now: float) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM resource_leases WHERE released_at IS NULL AND expires_at > ?", (_iso(now),)
        ).fetchall()

    def active_leases(self) -> list[ResourceLease]:
        rows = self._active_rows(self.clock())
        out = []
        for r in rows:
            holder, _, workload = r["holder"].partition("@")
            resource, exclusive = self._split_resource(r["resource"])
            out.append(ResourceLease(lease_id=r["lease_id"], holder=holder, resource=resource,
                                     amount=int(r["amount"]), expires_at=0.0,
                                     workload=WorkloadClass(workload or "inference"), exclusive=exclusive))
        return out

    @staticmethod
    def _split_resource(stored: str) -> tuple[str, bool]:
        if stored.endswith(f":{EXCLUSIVE_MARKER}"):
            return stored[: -len(EXCLUSIVE_MARKER) - 1], True
        return stored, False

    def committed(self, device_id: str, *, now: float | None = None) -> int:
        now = self.clock() if now is None else now
        total = 0
        for r in self._active_rows(now):
            resource, _ = self._split_resource(r["resource"])
            if resource == device_id:
                total += int(r["amount"])
        return total

    def usage_report(self) -> dict[str, Any]:
        """Per-device committed/free bytes. Committed is from leases, never from a device query."""
        now = self.clock()
        devices = []
        for device in sorted(self.devices.values(), key=lambda d: d.device_id):
            committed = self.committed(device.device_id, now=now)
            devices.append({
                "device_id": device.device_id, "kind": device.kind.value,
                "total_bytes": device.total_bytes, "committed_bytes": committed,
                "free_bytes": device.total_bytes - committed,
                "exclusively_held_by": self._exclusive_holder(device.device_id, now),
            })
        return {"generated_at": utc_now(), "devices": devices,
                "active_lease_count": len(self._active_rows(now))}

    def _exclusive_holder(self, device_id: str, now: float) -> str | None:
        for r in self._active_rows(now):
            resource, exclusive = self._split_resource(r["resource"])
            if resource == device_id and exclusive:
                return str(r["holder"]).partition("@")[0]
        return None

    def gpu_validation_status(self) -> tuple[GpuValidationStatus, str]:
        """GPU behaviour is only ever reported as validated when a GPU is actually present."""
        gpus = [d for d in self.devices.values() if d.kind is DeviceKind.GPU]
        if not gpus:
            return (GpuValidationStatus.BLOCKED_NO_DEVICE,
                    "no GPU device in the inventory; GPU paths cannot be validated on this host")
        return (GpuValidationStatus.BLOCKED_NOT_RUN,
                f"{len(gpus)} GPU device(s) present but no validation run has been recorded")

    # ------------------------------------------------------------------ admission
    def _requirements(self, request: ResourceRequest) -> list[tuple[DeviceKind, int]]:
        return [(DeviceKind.GPU, request.vram_bytes),
                (DeviceKind.HOST_RAM, request.host_ram_bytes),
                (DeviceKind.NVME, request.disk_bytes)]

    def _candidate_devices(self, kind: DeviceKind) -> list[Device]:
        return sorted((d for d in self.devices.values() if d.kind is kind), key=lambda d: d.device_id)

    def admit(self, request: ResourceRequest, *, holder: str, ttl: float = 300.0,
              device_id: str | None = None) -> AdmissionDecision:
        """Reserve every resource the request needs, or refuse with reasons. All-or-nothing."""
        if ttl <= 0:
            raise InvariantViolation("ttl must be positive")
        policy = self.policy_for(request.workload)
        reasons: list[str] = []

        if request.estimate_source is EstimateSource.UNKNOWN:
            reasons.append("unknown_estimate: no measured or declared resource estimate")
            return AdmissionDecision(request_id=request.request_id, admitted=False, reasons=tuple(reasons))

        with write_transaction(self.conn):
            now = self.clock()
            self._reclaim_expired(now)
            placements: list[Placement] = []
            for kind, amount in self._requirements(request):
                if amount == 0:
                    continue
                candidates = self._candidate_devices(kind)
                if not candidates:
                    reasons.append(f"no_device: host has no {kind.value} device")
                    continue
                chosen = None
                # Why each candidate was skipped. Reported only if *no* device of this kind fits, so
                # one busy GPU does not refuse a request that another GPU can serve.
                skipped: list[str] = []
                for device in candidates:
                    if device_id is not None and device.device_id != device_id:
                        skipped.append(f"device_not_requested: {device.device_id} != {device_id}")
                        continue
                    cap = policy.per_request_cap(device)
                    if amount > cap:
                        skipped.append(
                            f"request_exceeds_cap: {amount} > {cap} on {device.device_id} "
                            f"(policy {policy.workload.value}, headroom {policy.headroom_fraction})")
                        continue
                    if kind is DeviceKind.GPU:
                        holder_name = self._exclusive_holder(device.device_id, now)
                        if holder_name is not None:
                            skipped.append(f"gpu_exclusively_held: {device.device_id} held by {holder_name}")
                            continue
                        if policy.exclusive_gpu and self.committed(device.device_id, now=now) > 0:
                            skipped.append(
                                f"exclusive_gpu_required: {device.device_id} already has other tenants")
                            continue
                    free = policy.usable_bytes(device) - self.committed(device.device_id, now=now)
                    if amount > free:
                        skipped.append(
                            f"insufficient_{kind.value}: need {amount}, usable free {max(free, 0)} "
                            f"on {device.device_id}")
                        continue
                    chosen = device
                    break
                if chosen is None:
                    reasons.extend(skipped)
                    continue
                placements.append(Placement(resource=chosen.device_id, amount=amount))

            needed = len([1 for _k, a in self._requirements(request) if a > 0])
            if reasons or len(placements) != needed:
                if not reasons:
                    reasons.append("admission_incomplete: not every required resource could be placed")
                return AdmissionDecision(request_id=request.request_id, admitted=False, reasons=tuple(reasons))

            lease_ids: list[str] = []
            for placement in placements:
                device = self.devices[placement.resource]
                exclusive = device.kind is DeviceKind.GPU and policy.exclusive_gpu
                lease_id = "lse-" + uuid.uuid4().hex
                stored = f"{placement.resource}:{EXCLUSIVE_MARKER}" if exclusive else placement.resource
                self.conn.execute(
                    "INSERT INTO resource_leases(lease_id, holder, resource, amount, acquired_at,"
                    " heartbeat_at, expires_at, released_at) VALUES (?,?,?,?,?,?,?,NULL)",
                    (lease_id, f"{holder}@{request.workload.value}", stored, placement.amount,
                     _iso(now), _iso(now), _iso(now + ttl)))
                lease_ids.append(lease_id)
            return AdmissionDecision(request_id=request.request_id, admitted=True,
                                     placements=tuple(placements), lease_ids=tuple(lease_ids))

    # ------------------------------------------------------------------ lease lifecycle
    def _row(self, lease_id: str) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM resource_leases WHERE lease_id=?", (lease_id,)).fetchone()

    def _require_live(self, lease_id: str, now: float) -> sqlite3.Row:
        row = self._row(lease_id)
        if row is None:
            raise SchedulerError(f"unknown lease {lease_id}")
        if row["released_at"] is not None:
            raise SchedulerError(f"lease {lease_id} was already released")
        if row["expires_at"] <= _iso(now):
            raise SchedulerError(f"lease {lease_id} expired at {row['expires_at']}")
        return row

    def heartbeat(self, lease_id: str, ttl: float = 300.0) -> bool:
        """Extend a live lease. Returns False if it is gone; never resurrects an expired lease."""
        with write_transaction(self.conn):
            now = self.clock()
            try:
                self._require_live(lease_id, now)
            except SchedulerError:
                return False
            self.conn.execute("UPDATE resource_leases SET heartbeat_at=?, expires_at=? WHERE lease_id=?",
                              (_iso(now), _iso(now + ttl), lease_id))
        return True

    def release(self, lease_ids: str | Sequence[str]) -> int:
        """Release leases. Releasing an already-released or expired lease is a no-op, not an error."""
        ids = [lease_ids] if isinstance(lease_ids, str) else list(lease_ids)
        released = 0
        with write_transaction(self.conn):
            now = _iso(self.clock())
            for lease_id in ids:
                cur = self.conn.execute(
                    "UPDATE resource_leases SET released_at=? WHERE lease_id=? AND released_at IS NULL",
                    (now, lease_id))
                released += cur.rowcount
        return released

    def _reclaim_expired(self, now: float) -> int:
        """Mark expired, unreleased leases as released. Must run inside a write transaction."""
        cur = self.conn.execute(
            "UPDATE resource_leases SET released_at=? WHERE released_at IS NULL AND expires_at <= ?",
            (_iso(now), _iso(now)))
        return cur.rowcount

    def reclaim_expired(self) -> int:
        with write_transaction(self.conn):
            return self._reclaim_expired(self.clock())

    # ------------------------------------------------------------------ OOM feedback
    def record_oom(self, decision: AdmissionDecision, *, observed_peak_bytes: int,
                   semantic_key: str | None = None) -> None:
        """Release the leases and remember the observed peak, so the retry is not the same gamble."""
        if observed_peak_bytes < 0:
            raise InvariantViolation("observed_peak_bytes must be non-negative")
        self.release(decision.lease_ids)
        if semantic_key:
            self._measured_peaks.setdefault(semantic_key, {})["vram_bytes"] = observed_peak_bytes

    def measured_peak(self, semantic_key: str) -> dict[str, int] | None:
        return dict(self._measured_peaks[semantic_key]) if semantic_key in self._measured_peaks else None

    def next_request_after_oom(self, request: ResourceRequest, *, factor: float = 1.5) -> ResourceRequest:
        """Grow the estimate from the measured peak when one exists; otherwise from the last ask."""
        from dataclasses import replace

        base = request.vram_bytes
        if request.semantic_key:
            measured = self._measured_peaks.get(request.semantic_key, {}).get("vram_bytes")
            if measured is not None:
                base = max(base, measured)
        return replace(request, vram_bytes=int(base * factor), estimate_source=EstimateSource.MEASURED)

    # ------------------------------------------------------------------ context manager
    @contextmanager
    def reservation(self, request: ResourceRequest, *, holder: str, ttl: float = 300.0) -> Iterator[AdmissionDecision]:
        """Admit, yield, and always release - even if the body raises."""
        decision = self.admit(request, holder=holder, ttl=ttl)
        try:
            yield decision
        finally:
            if decision.admitted:
                self.release(decision.lease_ids)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "ResourceScheduler":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
