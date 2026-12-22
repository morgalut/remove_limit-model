"""Ports for publishing and reading computation results (stage S05).

``ArtifactSink`` is the narrow contract S05 needs from content-addressed storage: atomic publish
and digest-verified reads. The local filesystem adapter lives in
``infrastructure/compute/cache_store.py``; S03's CAS can implement the same Protocol later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class PublishedArtifact:
    digest: str          # sha256:<hex> of the exact bytes
    size: int
    location: str        # adapter-specific locator (path for the local sink)
    bytes_written: int   # 0 when an identical verified object already existed


@runtime_checkable
class ArtifactSink(Protocol):
    def publish(self, data: bytes) -> PublishedArtifact:
        """Atomically store ``data`` (tmp write, fsync, rename) and return its content digest."""
        ...

    def read(self, digest: str) -> bytes:
        """Return the bytes for ``digest``; raise ``ArtifactIntegrityError`` if they do not hash to it."""
        ...

    def verify(self, digest: str) -> bool:
        """True only if the object exists and its bytes hash to ``digest``."""
        ...

    def delete(self, digest: str) -> int:
        """Remove an (unpinned, evicted) object; return bytes freed."""
        ...


# Alias used by callers that think of the sink as the place results are published to.
ResultPublisher = ArtifactSink
