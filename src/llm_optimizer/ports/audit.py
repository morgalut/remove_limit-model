"""Audit ports: append-only sink for committed outbox events (spec section 13: SQLite + append-only audit)."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class AuditSinkPort(Protocol):
    def append(self, records: Sequence[Mapping[str, Any]]) -> int:
        """Durably append records (each has a unique increasing ``outbox_id``); return count newly written.

        Must be idempotent for records already appended (at-least-once delivery from the outbox).
        """
        ...

    def last_outbox_id(self) -> int: ...
