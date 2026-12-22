"""Local filesystem ArtifactSink and cache eviction (spec section 10, stage S05).

Objects are content addressed: ``<root>/objects/<hex[:2]>/<hex>``. Publish writes a temporary file,
fsyncs it, atomically renames it into place and fsyncs the directory. An existing object is never
overwritten: if it verifies it is reused; if it is corrupt it is moved to ``quarantine/`` (kept as
evidence) before the fresh bytes are written. Reads always re-hash.

Eviction applies only to the compute cache. Pinned entries are never evicted. The persistent
artifact registry (S03) is not an evictable cache and is never touched here.
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from ...domain.canonical import DIGEST_PREFIX, is_digest
from ...domain.errors import InvariantViolation
from ...domain.job import ArtifactIntegrityError, LedgerStatus
from ...ports.cache import PublishedArtifact
from .ledger import ComputeLedger


def _hex(digest: str) -> str:
    if not is_digest(digest):
        raise InvariantViolation(f"not a sha256 digest: {digest!r}")
    return digest[len(DIGEST_PREFIX):]


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class LocalArtifactSink:
    """Content-addressed local store implementing ``ports.cache.ArtifactSink``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        for sub in ("objects", "tmp", "quarantine"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def path_for(self, digest: str) -> Path:
        h = _hex(digest)
        return self.root / "objects" / h[:2] / h

    @staticmethod
    def digest_bytes(data: bytes) -> str:
        return DIGEST_PREFIX + hashlib.sha256(data).hexdigest()

    def _file_digest(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return DIGEST_PREFIX + h.hexdigest()

    def verify(self, digest: str) -> bool:
        path = self.path_for(digest)
        try:
            return self._file_digest(path) == digest
        except FileNotFoundError:
            return False

    def read(self, digest: str) -> bytes:
        path = self.path_for(digest)
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            raise ArtifactIntegrityError(f"object {digest} is missing") from exc
        if self.digest_bytes(data) != digest:
            raise ArtifactIntegrityError(f"object {digest} failed hash verification")
        return data

    def quarantine(self, digest: str) -> Path | None:
        path = self.path_for(digest)
        if not path.exists():
            return None
        dest = self.root / "quarantine" / f"{_hex(digest)}.{time.time_ns()}.{uuid.uuid4().hex[:8]}"
        try:
            os.replace(path, dest)
        except FileNotFoundError:
            return None
        return dest

    def publish(self, data: bytes) -> PublishedArtifact:
        if not isinstance(data, (bytes, bytearray)):
            raise InvariantViolation("publish expects bytes")
        data = bytes(data)
        digest = self.digest_bytes(data)
        path = self.path_for(digest)
        if path.exists():
            if self.verify(digest):
                return PublishedArtifact(digest=digest, size=len(data), location=str(path), bytes_written=0)
            self.quarantine(digest)  # corrupt existing object: keep as evidence, never serve
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "tmp" / f"{_hex(digest)}.{uuid.uuid4().hex}.tmp"
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            _fsync_dir(path.parent)
        finally:
            if tmp.exists():
                tmp.unlink()
        if not self.verify(digest):
            raise ArtifactIntegrityError(f"published object {digest} failed verification")
        return PublishedArtifact(digest=digest, size=len(data), location=str(path), bytes_written=len(data))

    def delete(self, digest: str) -> int:
        path = self.path_for(digest)
        try:
            size = path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            return 0
        return size


@dataclass(frozen=True)
class EvictionReport:
    evicted_keys: tuple[str, ...]
    bytes_freed: int
    used_bytes_after: int
    quota_bytes: int
    pinned_bytes: int
    quota_met: bool


def evict_to_quota(ledger: ComputeLedger, sink: LocalArtifactSink, quota_bytes: int) -> EvictionReport:
    """Evict least-recently-used unpinned succeeded entries until cache usage <= ``quota_bytes``.

    Usage counts each distinct result digest once. A blob is deleted only when no remaining
    succeeded entry references it. Pinned entries are never evicted, even if the quota stays unmet.
    """
    if quota_bytes < 0:
        raise InvariantViolation("quota must be non-negative")
    live = [e for e in ledger.entries() if e.status is LedgerStatus.SUCCEEDED]

    def usage(entries) -> int:
        return sum({e.result_digest: e.result_size or 0 for e in entries}.values())

    used = usage(live)
    pinned_bytes = usage([e for e in live if e.pinned])
    evicted: list[str] = []
    freed = 0
    candidates = sorted((e for e in live if not e.pinned), key=lambda e: (e.last_access or 0.0, e.key))
    for e in candidates:
        if used <= quota_bytes:
            break
        if not ledger.mark_evicted(e.key):
            continue
        evicted.append(e.key)
        if e.result_digest and not ledger.digest_referenced(e.result_digest):
            freed += sink.delete(e.result_digest)
            used -= e.result_size or 0
    return EvictionReport(evicted_keys=tuple(evicted), bytes_freed=freed, used_bytes_after=used,
                          quota_bytes=quota_bytes, pinned_bytes=pinned_bytes, quota_met=used <= quota_bytes)
