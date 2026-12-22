"""ArtifactStorePort (spec section 08: RegisterArtifact -> ArtifactStorePort).

Implemented by ``infrastructure.persistence.cas.ContentAddressedStore``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, runtime_checkable

from ..domain.artifacts import ArtifactKind
from ..domain.model_artifact import ArtifactManifest


@dataclass(frozen=True)
class StoredObject:
    """A published, read-only CAS object."""

    digest: str
    manifest: ArtifactManifest
    path: Path  # object directory: <root>/cas/<aa>/<hex>/ containing manifest.json and data/
    created: bool  # False when the import was an idempotent duplicate

    @property
    def data_path(self) -> Path:
        return self.path / "data"


@runtime_checkable
class ArtifactStorePort(Protocol):
    def import_path(self, source: Path, kind: ArtifactKind, *, files: Iterable[str] | None = None) -> StoredObject: ...
    def verify(self, digest: str) -> ArtifactManifest: ...  # raises IntegrityError (after quarantine)
    def exists(self, digest: str) -> bool: ...
    def object_path(self, digest: str) -> Path: ...
    def list_digests(self) -> list[str]: ...
