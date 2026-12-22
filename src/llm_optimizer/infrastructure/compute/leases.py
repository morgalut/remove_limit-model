"""Lease heartbeating for the singleflight winner (spec section 10 / 12: leases with fencing tokens
and heartbeats). The fencing check itself lives in ``ComputeLedger.commit_*``."""

from __future__ import annotations

import threading

from ...ports.lease import Lease, LeaseLedgerPort


class LeaseKeeper:
    """Context manager that renews ``lease`` every ``ttl / 3`` seconds on a daemon thread.

    ``lost`` becomes True once a heartbeat is refused (token superseded or lease expired); the
    worker's eventual commit will then be rejected by the ledger regardless.
    """

    def __init__(self, ledger: LeaseLedgerPort, lease: Lease, ttl: float, *, enabled: bool = True) -> None:
        self._ledger = ledger
        self.lease = lease
        self._ttl = ttl
        self._enabled = enabled
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.lost = False
        self.beats = 0

    def _run(self) -> None:
        interval = max(self._ttl / 3.0, 0.005)
        while not self._stop.wait(interval):
            try:
                ok = self._ledger.heartbeat(self.lease, self._ttl)
            except Exception:  # pragma: no cover - transient DB error: let the lease expire safely
                ok = False
            if not ok:
                self.lost = True
                return
            self.beats += 1

    def __enter__(self) -> "LeaseKeeper":
        if self._enabled:
            self._thread = threading.Thread(target=self._run, name=f"lease-{self.lease.token}", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
