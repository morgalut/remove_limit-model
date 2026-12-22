"""SQLite compute ledger for local singleflight (spec section 10, stage S05).

This is S05's own database file and schema (``compute_*`` tables); it is independent of the main
S03 registry database. Invariants:

* ``compute_entries.key`` is UNIQUE; claims run inside ``BEGIN IMMEDIATE`` so exactly one caller
  wins a vacant/expired/retryable key.
* Every win increments the per-key fencing token. ``commit_*`` succeed only if the caller's token
  is the current token, the entry is still ``running`` and the lease has not expired.
* Success is recorded only after the caller has published and verified the result bytes.
* ``compute_attempts`` is append-only per attempt: a retry is a new row (new attempt number and
  token) under the same key; a prior attempt's record is never replaced.
* ``compute_events`` is an append-only audit log (hits, waits, reclaims, corruption, evictions).
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator

from ...domain.canonical import is_digest
from ...domain.errors import InvariantViolation, ReasonCode, is_retryable
from ...domain.job import (
    AttemptStatus,
    CacheClass,
    CacheScope,
    CacheScopeViolation,
    LedgerStatus,
    StaleLeaseError,
    scope_may_read,
)
from ...ports.lease import ClaimResult, EntryView, Lease

LEDGER_SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS compute_meta (
    name TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS compute_entries (
    key TEXT NOT NULL UNIQUE,
    cache_class TEXT NOT NULL,
    scope TEXT NOT NULL,
    status TEXT NOT NULL,
    fencing_token INTEGER NOT NULL,
    lease_owner TEXT,
    lease_expires_at REAL,
    heartbeat_at REAL,
    attempts INTEGER NOT NULL,
    last_reason TEXT,
    result_digest TEXT,
    result_size INTEGER,
    pinned INTEGER NOT NULL DEFAULT 0,
    last_access REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS compute_attempts (
    key TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    fencing_token INTEGER NOT NULL,
    owner TEXT NOT NULL,
    status TEXT NOT NULL,
    reason_code TEXT,
    result_digest TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    UNIQUE (key, attempt),
    UNIQUE (key, fencing_token)
);
CREATE TABLE IF NOT EXISTS compute_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL,
    event TEXT NOT NULL,
    detail TEXT,
    at REAL NOT NULL
);
"""

_ENTRY_COLS = ("key, cache_class, scope, status, fencing_token, lease_owner, lease_expires_at, attempts, "
               "last_reason, result_digest, result_size, pinned, last_access")


def _view(row: tuple) -> EntryView:
    return EntryView(
        key=row[0], cache_class=CacheClass(row[1]), scope=CacheScope(row[2]), status=LedgerStatus(row[3]),
        fencing_token=row[4], lease_owner=row[5], lease_expires_at=row[6], attempts=row[7],
        last_reason=row[8], result_digest=row[9], result_size=row[10], pinned=bool(row[11]), last_access=row[12],
    )


class ComputeLedger:
    """Process- and thread-safe ledger. Each operation opens its own connection (SQLite WAL)."""

    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time, busy_timeout: float = 30.0) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._busy_timeout = busy_timeout
        self._init_schema()

    # ------------------------------------------------------------------ connection helpers
    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.path), timeout=self._busy_timeout, isolation_level=None)
        con.execute(f"PRAGMA busy_timeout={int(self._busy_timeout * 1000)}")
        con.execute("PRAGMA synchronous=FULL")
        return con

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            else:
                con.execute("COMMIT")
        finally:
            con.close()

    def _init_schema(self) -> None:
        con = self._connect()
        try:
            for _ in range(50):
                try:
                    con.execute("PRAGMA journal_mode=WAL")
                    break
                except sqlite3.OperationalError:
                    time.sleep(0.02)
        finally:
            con.close()
        with self._tx() as con:
            for stmt in _SCHEMA.strip().split(";"):
                if stmt.strip():
                    con.execute(stmt)
            row = con.execute("SELECT value FROM compute_meta WHERE name='schema_version'").fetchone()
            if row is None:
                con.execute("INSERT INTO compute_meta(name, value) VALUES ('schema_version', ?)",
                            (str(LEDGER_SCHEMA_VERSION),))
            elif int(row[0]) != LEDGER_SCHEMA_VERSION:
                raise InvariantViolation(f"unsupported compute ledger schema {row[0]}")

    @staticmethod
    def _event(con: sqlite3.Connection, key: str, event: str, detail: str, at: float) -> None:
        con.execute("INSERT INTO compute_events(key, event, detail, at) VALUES (?, ?, ?, ?)", (key, event, detail, at))

    # ------------------------------------------------------------------ claim
    def claim(self, key: str, *, owner: str, cache_class: CacheClass, scope: CacheScope,
              requester_scope: CacheScope, ttl: float, max_attempts: int = 3) -> ClaimResult:
        if not is_digest(key):
            raise InvariantViolation(f"ledger key must be a semantic key digest, got {key!r}")
        if ttl <= 0 or max_attempts < 1:
            raise InvariantViolation("ttl must be positive and max_attempts >= 1")
        cache_class, scope, requester_scope = CacheClass(cache_class), CacheScope(scope), CacheScope(requester_scope)
        if not scope_may_read(scope, requester_scope):
            raise CacheScopeViolation(f"{requester_scope.value} scope may not request {scope.value}-private key {key}")
        with self._tx() as con:
            now = self._clock()
            row = con.execute(f"SELECT {_ENTRY_COLS} FROM compute_entries WHERE key=?", (key,)).fetchone()
            if row is None:
                con.execute(
                    "INSERT INTO compute_entries(key, cache_class, scope, status, fencing_token, lease_owner, "
                    "lease_expires_at, heartbeat_at, attempts, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, 1, ?, ?, ?, 1, ?, ?)",
                    (key, cache_class.value, scope.value, LedgerStatus.RUNNING.value, owner, now + ttl, now, now, now))
                return self._start_attempt(con, key, 1, 1, owner, now, ttl, reclaimed=False)
            e = _view(row)
            if not scope_may_read(e.scope, requester_scope):
                raise CacheScopeViolation(f"{requester_scope.value} scope may not read {e.scope.value}-private key {key}")
            if e.cache_class is not cache_class or e.scope is not scope:
                raise InvariantViolation(f"key {key} already registered as {e.cache_class.value}/{e.scope.value}")
            if e.status is LedgerStatus.SUCCEEDED:
                con.execute("UPDATE compute_entries SET last_access=? WHERE key=?", (now, key))
                self._event(con, key, "hit", owner, now)
                return ClaimResult(kind="hit", key=key, digest=e.result_digest, size=e.result_size, attempt=e.attempts)
            if e.status is LedgerStatus.RUNNING:
                if e.lease_expires_at is not None and e.lease_expires_at > now:
                    return ClaimResult(kind="wait", key=key, holder=e.lease_owner, attempt=e.attempts)
                # Expired lease: the old attempt is marked expired, a new fenced attempt begins.
                con.execute("UPDATE compute_attempts SET status=?, ended_at=? WHERE key=? AND fencing_token=?",
                            (AttemptStatus.EXPIRED.value, now, key, e.fencing_token))
                self._event(con, key, "reclaim", f"expired token {e.fencing_token} owner {e.lease_owner}", now)
                return self._new_attempt(con, e, owner, now, ttl, reclaimed=True)
            if e.status is LedgerStatus.FAILED:
                reason = ReasonCode(e.last_reason) if e.last_reason else ReasonCode.FAILED_TEST
                if is_retryable(reason) and e.attempts < max_attempts:
                    return self._new_attempt(con, e, owner, now, ttl, reclaimed=False)
                return ClaimResult(kind="failed", key=key, reason=reason, attempt=e.attempts)
            # EVICTED or CORRUPT: recompute as a new attempt under the same key.
            return self._new_attempt(con, e, owner, now, ttl, reclaimed=False)

    def _new_attempt(self, con: sqlite3.Connection, e: EntryView, owner: str, now: float, ttl: float,
                     *, reclaimed: bool) -> ClaimResult:
        token, attempt = e.fencing_token + 1, e.attempts + 1
        con.execute(
            "UPDATE compute_entries SET status=?, fencing_token=?, lease_owner=?, lease_expires_at=?, heartbeat_at=?, "
            "attempts=?, updated_at=? WHERE key=?",
            (LedgerStatus.RUNNING.value, token, owner, now + ttl, now, attempt, now, e.key))
        return self._start_attempt(con, e.key, attempt, token, owner, now, ttl, reclaimed=reclaimed)

    def _start_attempt(self, con: sqlite3.Connection, key: str, attempt: int, token: int, owner: str, now: float,
                       ttl: float, *, reclaimed: bool) -> ClaimResult:
        con.execute("INSERT INTO compute_attempts(key, attempt, fencing_token, owner, status, started_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)", (key, attempt, token, owner, AttemptStatus.RUNNING.value, now))
        lease = Lease(key=key, token=token, owner=owner, attempt=attempt, expires_at=now + ttl)
        return ClaimResult(kind="won", key=key, lease=lease, reclaimed=reclaimed, attempt=attempt)

    # ------------------------------------------------------------------ lease maintenance and commit
    def _check_current(self, con: sqlite3.Connection, lease: Lease, now: float) -> None:
        row = con.execute("SELECT status, fencing_token, lease_expires_at FROM compute_entries WHERE key=?",
                          (lease.key,)).fetchone()
        if row is None:
            raise StaleLeaseError(f"no ledger entry for {lease.key}")
        status, token, expires = row
        if token != lease.token or status != LedgerStatus.RUNNING.value:
            raise StaleLeaseError(f"token {lease.token} is stale for {lease.key} (current {token}, status {status})")
        if expires is None or expires <= now:
            raise StaleLeaseError(f"lease token {lease.token} for {lease.key} expired")

    def heartbeat(self, lease: Lease, ttl: float) -> bool:
        with self._tx() as con:
            now = self._clock()
            try:
                self._check_current(con, lease, now)
            except StaleLeaseError:
                return False
            con.execute("UPDATE compute_entries SET lease_expires_at=?, heartbeat_at=?, updated_at=? WHERE key=?",
                        (now + ttl, now, now, lease.key))
            return True

    def _reject(self, lease: Lease, why: str) -> None:
        with self._tx() as con:
            now = self._clock()
            con.execute("UPDATE compute_attempts SET status=?, ended_at=COALESCE(ended_at, ?) "
                        "WHERE key=? AND fencing_token=? AND status=?",
                        (AttemptStatus.REJECTED.value, now, lease.key, lease.token, AttemptStatus.RUNNING.value))
            self._event(con, lease.key, "stale_commit_rejected", f"token {lease.token}: {why}", now)

    def commit_success(self, lease: Lease, digest: str, size: int) -> None:
        """Record success. Call only after the bytes were published and their hash verified."""
        if not is_digest(digest) or size < 0:
            raise InvariantViolation("commit_success requires a sha256 digest and a size")
        try:
            with self._tx() as con:
                now = self._clock()
                self._check_current(con, lease, now)
                con.execute(
                    "UPDATE compute_entries SET status=?, result_digest=?, result_size=?, lease_owner=NULL, "
                    "lease_expires_at=NULL, last_reason=?, last_access=?, updated_at=? WHERE key=?",
                    (LedgerStatus.SUCCEEDED.value, digest, size, ReasonCode.OK.value, now, now, lease.key))
                con.execute("UPDATE compute_attempts SET status=?, reason_code=?, result_digest=?, ended_at=? "
                            "WHERE key=? AND fencing_token=?",
                            (AttemptStatus.SUCCEEDED.value, ReasonCode.OK.value, digest, now, lease.key, lease.token))
        except StaleLeaseError as exc:
            self._reject(lease, str(exc))
            raise

    def commit_failure(self, lease: Lease, reason: ReasonCode, detail: str = "") -> None:
        reason = ReasonCode(reason)
        if reason is ReasonCode.OK:
            raise InvariantViolation("commit_failure requires a failure reason")
        try:
            with self._tx() as con:
                now = self._clock()
                self._check_current(con, lease, now)
                con.execute(
                    "UPDATE compute_entries SET status=?, last_reason=?, lease_owner=NULL, lease_expires_at=NULL, "
                    "updated_at=? WHERE key=?", (LedgerStatus.FAILED.value, reason.value, now, lease.key))
                con.execute("UPDATE compute_attempts SET status=?, reason_code=?, ended_at=? "
                            "WHERE key=? AND fencing_token=?",
                            (AttemptStatus.FAILED.value, reason.value, now, lease.key, lease.token))
                self._event(con, lease.key, "failure", f"{reason.value} {detail}".strip(), now)
        except StaleLeaseError as exc:
            self._reject(lease, str(exc))
            raise

    # ------------------------------------------------------------------ queries and maintenance
    def peek(self, key: str, requester_scope: CacheScope) -> EntryView | None:
        con = self._connect()
        try:
            row = con.execute(f"SELECT {_ENTRY_COLS} FROM compute_entries WHERE key=?", (key,)).fetchone()
        finally:
            con.close()
        if row is None:
            return None
        e = _view(row)
        if not scope_may_read(e.scope, CacheScope(requester_scope)):
            raise CacheScopeViolation(f"{CacheScope(requester_scope).value} scope may not read {e.scope.value}-private key")
        return e

    def now(self) -> float:
        return self._clock()

    def mark_corrupt(self, key: str, digest: str, detail: str = "") -> bool:
        """Invalidate a succeeded entry whose stored bytes failed verification. Returns True if changed."""
        with self._tx() as con:
            now = self._clock()
            cur = con.execute("UPDATE compute_entries SET status=?, updated_at=? WHERE key=? AND status=? "
                              "AND result_digest=?",
                              (LedgerStatus.CORRUPT.value, now, key, LedgerStatus.SUCCEEDED.value, digest))
            self._event(con, key, "corrupt", f"{digest} {detail}".strip(), now)
            return cur.rowcount == 1

    def record_event(self, key: str, event: str, detail: str = "") -> None:
        with self._tx() as con:
            self._event(con, key, event, detail, self._clock())

    def set_pinned(self, key: str, pinned: bool) -> None:
        with self._tx() as con:
            cur = con.execute("UPDATE compute_entries SET pinned=? WHERE key=?", (1 if pinned else 0, key))
            if cur.rowcount != 1:
                raise InvariantViolation(f"cannot pin unknown key {key}")

    def mark_evicted(self, key: str) -> bool:
        """Evict a succeeded, unpinned entry (atomic re-check). Returns True if evicted."""
        with self._tx() as con:
            now = self._clock()
            cur = con.execute("UPDATE compute_entries SET status=?, updated_at=? WHERE key=? AND status=? AND pinned=0",
                              (LedgerStatus.EVICTED.value, now, key, LedgerStatus.SUCCEEDED.value))
            if cur.rowcount == 1:
                self._event(con, key, "evict", "", now)
            return cur.rowcount == 1

    def entries(self) -> list[EntryView]:
        con = self._connect()
        try:
            rows = con.execute(f"SELECT {_ENTRY_COLS} FROM compute_entries ORDER BY key").fetchall()
        finally:
            con.close()
        return [_view(r) for r in rows]

    def digest_referenced(self, digest: str) -> bool:
        con = self._connect()
        try:
            row = con.execute("SELECT COUNT(*) FROM compute_entries WHERE result_digest=? AND status=?",
                              (digest, LedgerStatus.SUCCEEDED.value)).fetchone()
        finally:
            con.close()
        return row[0] > 0

    def attempts(self, key: str) -> list[dict]:
        con = self._connect()
        try:
            rows = con.execute("SELECT attempt, fencing_token, owner, status, reason_code, result_digest "
                               "FROM compute_attempts WHERE key=? ORDER BY attempt", (key,)).fetchall()
        finally:
            con.close()
        return [dict(zip(("attempt", "fencing_token", "owner", "status", "reason_code", "result_digest"), r))
                for r in rows]

    def count_attempts(self, *, status: AttemptStatus | None = None) -> int:
        con = self._connect()
        try:
            if status is None:
                row = con.execute("SELECT COUNT(*) FROM compute_attempts").fetchone()
            else:
                row = con.execute("SELECT COUNT(*) FROM compute_attempts WHERE status=?",
                                  (AttemptStatus(status).value,)).fetchone()
        finally:
            con.close()
        return row[0]

    def events(self, key: str | None = None) -> list[tuple[str, str, str]]:
        con = self._connect()
        try:
            if key is None:
                rows = con.execute("SELECT key, event, detail FROM compute_events ORDER BY id").fetchall()
            else:
                rows = con.execute("SELECT key, event, detail FROM compute_events WHERE key=? ORDER BY id",
                                   (key,)).fetchall()
        finally:
            con.close()
        return [tuple(r) for r in rows]
