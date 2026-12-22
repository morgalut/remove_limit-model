"""Outbox drain to an append-only JSONL audit log (spec section 13: append logs after commit).

Audit events and outbox rows are written in the same SQLite transaction as the change. After
commit, ``drain_outbox`` appends pending outbox records to the JSONL log, then marks them
delivered. Delivery is at-least-once; ``JsonlAuditLog`` deduplicates by ``outbox_id`` so a crash
between append and mark never produces duplicate lines.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...domain.canonical import canonical_json
from ...ports.audit import AuditSinkPort
from .sqlite import utc_now, write_transaction

_TAIL = 64 * 1024


class JsonlAuditLog:
    """Append-only JSONL file. Lines are never rewritten; a torn final line is fenced off, not truncated."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _tail_lines(self) -> tuple[list[bytes], bool]:
        if not self.path.exists():
            return [], True
        size = self.path.stat().st_size
        if size == 0:
            return [], True
        with open(self.path, "rb") as fh:
            read = min(size, _TAIL)
            while True:
                fh.seek(size - read)
                buf = fh.read(read)
                lines = buf.split(b"\n")
                complete = buf.endswith(b"\n")
                parsed = [ln for ln in (lines[1:] if read < size else lines) if ln.strip()]
                if any(self._outbox_id(ln) is not None for ln in parsed) or read == size:
                    return parsed, complete
                read = min(size, read * 4)

    @staticmethod
    def _outbox_id(line: bytes) -> int | None:
        try:
            v = json.loads(line)
            return int(v["outbox_id"])
        except Exception:
            return None

    def last_outbox_id(self) -> int:
        lines, _ = self._tail_lines()
        for ln in reversed(lines):
            oid = self._outbox_id(ln)
            if oid is not None:
                return oid
        return 0

    def append(self, records: Sequence[Mapping[str, Any]]) -> int:
        lines, complete = self._tail_lines()
        last = 0
        for ln in reversed(lines):
            oid = self._outbox_id(ln)
            if oid is not None:
                last = oid
                break
        fresh = [r for r in sorted(records, key=lambda r: r["outbox_id"]) if int(r["outbox_id"]) > last]
        if not fresh:
            return 0
        payload = b"" if complete else b"\n"  # fence a torn line from a previous crash
        payload += b"".join(canonical_json(dict(r)).encode("utf-8") + b"\n" for r in fresh)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(fd, view):]
            os.fsync(fd)
        finally:
            os.close(fd)
        return len(fresh)

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for ln in self.path.read_bytes().split(b"\n"):
            if ln.strip():
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue  # fenced torn line
        return out


def pending_outbox(conn: sqlite3.Connection, limit: int = 1000) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT outbox_id, topic, payload_json FROM outbox WHERE delivered_at IS NULL"
                        " ORDER BY outbox_id LIMIT ?", (limit,)).fetchall()
    return [{"outbox_id": r[0], "topic": r[1], "event": json.loads(r[2])} for r in rows]


def drain_outbox(conn: sqlite3.Connection, sink: AuditSinkPort, *, batch: int = 1000) -> int:
    """Deliver committed outbox rows to ``sink``; return number of rows marked delivered.

    Runs under the single-writer lock so concurrent drainers cannot interleave.
    """
    total = 0
    while True:
        with write_transaction(conn):
            records = pending_outbox(conn, batch)
            if not records:
                return total
            sink.append(records)
            now = utc_now()
            conn.executemany("UPDATE outbox SET delivered_at=? WHERE outbox_id=?",
                             [(now, r["outbox_id"]) for r in records])
        total += len(records)
