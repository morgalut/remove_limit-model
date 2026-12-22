"""Numbered SQL migrations with checksum pinning and pre-migration backup (spec section 13).

* ``migrations/NNNN_name.sql`` files are applied in order, each in one transaction together
  with its ``schema_version`` row (version, name, sha256, applied_at).
* An already-applied migration whose file checksum changed aborts (migrations are immutable).
* Before applying migrations to a database that already has a schema, a consistent copy is
  written with the sqlite3 online backup API and checked with ``PRAGMA integrity_check``.
* A process-level ``flock`` serializes concurrent migrators.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[4] / "migrations"
_NAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    path: Path
    sql: str
    checksum: str


@dataclass
class MigrationReport:
    from_version: int
    to_version: int
    applied: list[int] = field(default_factory=list)
    backup_path: Path | None = None


def discover(migrations_dir: Path) -> list[Migration]:
    out: list[Migration] = []
    for p in sorted(Path(migrations_dir).glob("*.sql")):
        m = _NAME.match(p.name)
        if not m:
            raise MigrationError(f"badly named migration file {p.name}")
        raw = p.read_bytes()
        out.append(Migration(int(m.group(1)), m.group(2), p, raw.decode("utf-8"), hashlib.sha256(raw).hexdigest()))
    versions = [m.version for m in out]
    if versions != list(range(1, len(out) + 1)):
        raise MigrationError(f"migration versions must be contiguous from 1, got {versions}")
    return out


def _ensure_version_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_version ("
        " version INTEGER PRIMARY KEY, name TEXT NOT NULL, checksum TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )


def applied_versions(conn: sqlite3.Connection) -> dict[int, str]:
    _ensure_version_table(conn)
    return {int(r[0]): r[1] for r in conn.execute("SELECT version, checksum FROM schema_version")}


def current_version(conn: sqlite3.Connection) -> int:
    v = applied_versions(conn)
    return max(v) if v else 0


def backup_database(source: sqlite3.Connection | Path | str, dest: Path | str) -> Path:
    """Consistent online copy via the sqlite3 backup API (safe under WAL and concurrent readers)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise MigrationError(f"refusing to overwrite existing backup {dest}")
    own = not isinstance(source, sqlite3.Connection)
    src = sqlite3.connect(str(source)) if own else source
    try:
        dst = sqlite3.connect(str(dest))
        try:
            src.backup(dst)
            dst.execute("PRAGMA journal_mode=DELETE")  # self-contained single file
        finally:
            dst.close()
    finally:
        if own:
            src.close()
    fd = os.open(dest, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return dest


def integrity_check(path: Path | str) -> str:
    conn = sqlite3.connect(f"file:{Path(path)}?mode=ro", uri=True)
    try:
        return str(conn.execute("PRAGMA integrity_check").fetchone()[0])
    finally:
        conn.close()


def migrate(conn: sqlite3.Connection, db_path: Path | str, *, migrations_dir: Path | None = None,
            backup_dir: Path | None = None) -> MigrationReport:
    """Bring ``conn`` (opened with isolation_level=None) to the latest schema version."""
    db_path = Path(db_path)
    migrations = discover(migrations_dir or DEFAULT_MIGRATIONS_DIR)
    lock_path = db_path.with_name(db_path.name + ".migrate.lock")
    with open(lock_path, "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            applied = applied_versions(conn)
            by_version = {m.version: m for m in migrations}
            for v, checksum in applied.items():
                if v not in by_version:
                    raise MigrationError(f"database has unknown migration version {v} (newer code required)")
                if by_version[v].checksum != checksum:
                    raise MigrationError(f"migration {v} was modified after being applied (checksum mismatch)")
            start = max(applied) if applied else 0
            report = MigrationReport(from_version=start, to_version=start)
            pending = [m for m in migrations if m.version not in applied]
            if not pending:
                return report
            if start > 0:
                bdir = Path(backup_dir) if backup_dir else db_path.parent / "backups"
                stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                dest = bdir / f"{db_path.stem}.v{start}.{stamp}.{os.getpid()}.sqlite3"
                backup_database(conn, dest)
                status = integrity_check(dest)
                if status != "ok":
                    raise MigrationError(f"pre-migration backup failed integrity_check: {status}")
                report.backup_path = dest
            for m in pending:
                ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                script = (f"BEGIN IMMEDIATE;\n{m.sql}\n;\nINSERT INTO schema_version(version, name, checksum, applied_at)"
                          f" VALUES ({m.version:d}, '{m.name}', '{m.checksum}', '{ts}');\nCOMMIT;")
                try:
                    conn.executescript(script)
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                report.applied.append(m.version)
                report.to_version = m.version
            return report
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
