"""Startup reconciliation between the filesystem CAS and SQLite (spec section 13 'crash during write').

* Orphan staging dirs in ``tmp/`` (crash before publish) are removed.
* CAS objects without a DB row (crash after publish, before insert) are only *reported*:
  CAS content is never deleted automatically; re-running RegisterArtifact adopts them idempotently.
* DB rows whose CAS object is missing (e.g. quarantined) are reported.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .cas import ContentAddressedStore
from .sqlite import SqliteRegistry


@dataclass
class ReconcileReport:
    removed_tmp: list[str] = field(default_factory=list)
    unregistered_cas: list[str] = field(default_factory=list)
    missing_cas: list[str] = field(default_factory=list)
    pending_outbox: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def startup_reconcile(store: ContentAddressedStore, registry: SqliteRegistry, *, actor: str = "system:reconcile",
                      tmp_older_than_seconds: float = 0.0) -> ReconcileReport:
    """Run with no concurrent importers (or with a grace period via ``tmp_older_than_seconds``)."""
    report = ReconcileReport()
    report.removed_tmp = store.cleanup_tmp(older_than_seconds=tmp_older_than_seconds)
    on_disk = set(store.list_digests())
    in_db = registry.artifact_digests()
    report.unregistered_cas = sorted(on_disk - in_db)
    report.missing_cas = sorted(in_db - on_disk)
    report.pending_outbox = int(registry.conn.execute(
        "SELECT count(*) FROM outbox WHERE delivered_at IS NULL").fetchone()[0])
    registry.record_event("reconcile.completed", "store", str(store.root), report.to_dict(), actor=actor)
    return report
