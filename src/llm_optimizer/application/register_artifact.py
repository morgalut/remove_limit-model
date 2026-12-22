"""RegisterArtifact application service (spec section 08): verified import + lineage.

Order matters for crash safety: the CAS publish (rename + fsync) completes *before* the
registry row is inserted, so the database never points at an incomplete artifact. A crash in
between leaves an unregistered CAS object that reconciliation reports and a retry adopts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..domain.artifacts import ArtifactKind
from ..domain.model_artifact import ModelArtifact, artifact_id_for
from ..ports.artifact import ArtifactStorePort, StoredObject
from ..ports.registry_store import RegistryStorePort


@dataclass(frozen=True)
class RegistrationResult:
    artifact: ModelArtifact
    stored: StoredObject
    created: bool  # False when the digest was already registered (idempotent duplicate)


class RegisterArtifact:
    def __init__(self, store: ArtifactStorePort, registry: RegistryStorePort, *, actor: str = "system") -> None:
        self.store = store
        self.registry = registry
        self.actor = actor

    def execute(self, source: Path | str, kind: ArtifactKind, *, name: str = "", parent_ids: Iterable[str] = (),
                base_id: str | None = None, architecture: str | None = None, dtype: str | None = None,
                license_id: str | None = None, metadata: Mapping[str, Any] | None = None,
                files: Iterable[str] | None = None) -> RegistrationResult:
        parents = tuple(parent_ids)
        for pid in parents + ((base_id,) if base_id else ()):
            self.registry.get_artifact(pid)  # fail fast before copying bytes
        stored = self.store.import_path(Path(source), kind, files=files)
        artifact = ModelArtifact(id=artifact_id_for(stored.digest), digest=stored.digest, kind=kind, name=name,
                                 parent_ids=parents, base_id=base_id, architecture=architecture, dtype=dtype,
                                 license_id=license_id, size_bytes=stored.manifest.total_size,
                                 file_count=len(stored.manifest.files), metadata=dict(metadata or {}))
        registered, created = self.registry.register_artifact(artifact, stored.manifest, actor=self.actor)
        return RegistrationResult(artifact=registered, stored=stored, created=created)
