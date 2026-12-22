"""Artifacts bounded context (spec sections 03, 05, 08): immutable artifacts, manifests, datasets.

Pure domain code: no filesystem or database access. Infrastructure (CAS, SQLite) builds and
persists these values; identity is always ``digest_of(manifest)`` (canonical JSON + SHA-256).
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .artifacts import ARTIFACT_KINDS, ArtifactKind, ArtifactRef
from .canonical import digest_of, is_digest
from .errors import DomainError, InvariantViolation, PolicyViolation, ReasonCode

MANIFEST_SCHEMA_VERSION = 1
_HEX = frozenset("0123456789abcdef")


class IntegrityError(DomainError):
    """Stored bytes do not match their recorded digest (maps to ReasonCode.INTEGRITY_ERROR)."""

    reason_code = ReasonCode.INTEGRITY_ERROR

    def __init__(self, message: str, *, digest: str | None = None, quarantined_to: str | None = None) -> None:
        super().__init__(message)
        self.digest = digest
        self.quarantined_to = quarantined_to


class UnsafeImportError(PolicyViolation):
    """Importer refused a source (path escape, symlink, device file, pickle, size limit)."""

    def __init__(self, reason: str, path: str) -> None:
        super().__init__(f"{reason}: {path}")
        self.reason = reason
        self.path = path


def validate_relpath(path: str) -> str:
    """Return ``path`` if it is a safe, normalized, relative POSIX path; raise otherwise."""
    if not isinstance(path, str) or not path:
        raise UnsafeImportError("empty_path", repr(path))
    if "\x00" in path or "\\" in path:
        raise UnsafeImportError("illegal_character", path)
    if path.startswith("/") or (len(path) > 1 and path[1] == ":"):
        raise UnsafeImportError("absolute_path", path)
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise UnsafeImportError("path_traversal_or_unnormalized", path)
    if posixpath.normpath(path) != path:
        raise UnsafeImportError("path_traversal_or_unnormalized", path)
    return path


@dataclass(frozen=True)
class FileEntry:
    path: str
    size: int
    sha256: str  # bare 64-char hex of the file bytes

    def __post_init__(self) -> None:
        validate_relpath(self.path)
        if not isinstance(self.size, int) or isinstance(self.size, bool) or self.size < 0:
            raise InvariantViolation(f"invalid size for {self.path}")
        if len(self.sha256) != 64 or not set(self.sha256) <= _HEX:
            raise InvariantViolation(f"invalid sha256 for {self.path}")

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class ArtifactManifest:
    """Canonical content manifest. ``digest`` is the artifact identity."""

    kind: ArtifactKind
    files: tuple[FileEntry, ...]
    schema_version: int = MANIFEST_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.kind not in ARTIFACT_KINDS:
            raise InvariantViolation(f"unknown artifact kind {self.kind!r}")
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise InvariantViolation("unsupported manifest schema_version")
        if not self.files:
            raise InvariantViolation("an artifact must contain at least one file")
        paths = [f.path for f in self.files]
        if paths != sorted(paths):
            raise InvariantViolation("manifest files must be sorted by path")
        if len(set(paths)) != len(paths):
            raise InvariantViolation("duplicate path in manifest")
        # A path may not be both a file and a directory prefix of another file.
        pset = set(paths)
        for p in paths:
            parts = p.split("/")
            for i in range(1, len(parts)):
                if "/".join(parts[:i]) in pset:
                    raise InvariantViolation(f"path {p!r} nests under file {'/'.join(parts[:i])!r}")

    @property
    def total_size(self) -> int:
        return sum(f.size for f in self.files)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "kind": self.kind,
                "files": [f.to_dict() for f in self.files]}

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())

    @classmethod
    def build(cls, kind: ArtifactKind, files: list[FileEntry] | tuple[FileEntry, ...]) -> "ArtifactManifest":
        return cls(kind=kind, files=tuple(sorted(files, key=lambda f: f.path)))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ArtifactManifest":
        if set(d) != {"schema_version", "kind", "files"}:
            raise InvariantViolation("manifest has unexpected or missing keys")
        return cls(kind=d["kind"], schema_version=d["schema_version"],
                   files=tuple(FileEntry(path=f["path"], size=f["size"], sha256=f["sha256"]) for f in d["files"]))


def artifact_id_for(digest: str) -> str:
    """Deterministic artifact id derived from the content digest (one id per digest)."""
    if not is_digest(digest):
        raise InvariantViolation("artifact id requires a sha256 digest")
    return "art-" + digest.split(":", 1)[1][:32]


@dataclass(frozen=True)
class ModelArtifact:
    """Immutable registered artifact (spec 08: no overwrite). Used for every kind, not only models."""

    id: str
    digest: str
    kind: ArtifactKind
    name: str = ""
    parent_ids: tuple[str, ...] = ()
    base_id: str | None = None
    architecture: str | None = None
    dtype: str | None = None
    license_id: str | None = None
    size_bytes: int = 0
    file_count: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if not self.id:
            raise InvariantViolation("ModelArtifact.id must be non-empty")
        if not is_digest(self.digest):
            raise InvariantViolation("ModelArtifact.digest must be sha256:<64 hex>")
        if self.kind not in ARTIFACT_KINDS:
            raise InvariantViolation(f"unknown artifact kind {self.kind!r}")
        if not isinstance(self.parent_ids, tuple):
            object.__setattr__(self, "parent_ids", tuple(self.parent_ids))
        if self.id in self.parent_ids or self.base_id == self.id:
            raise InvariantViolation("an artifact cannot be its own parent or base")
        if len(set(self.parent_ids)) != len(self.parent_ids):
            raise InvariantViolation("duplicate parent id")
        if self.size_bytes < 0 or self.file_count < 0:
            raise InvariantViolation("size_bytes/file_count must be >= 0")
        # Freeze metadata so the value object is deeply read-only at the top level.
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def is_original(self) -> bool:
        return not self.parent_ids and self.base_id is None

    def to_ref(self) -> ArtifactRef:
        return ArtifactRef(id=self.id, digest=self.digest, kind=self.kind)


@dataclass(frozen=True)
class DatasetSnapshot:
    """Immutable dataset snapshot. Invariant: no sample appears in more than one split."""

    id: str
    content_hash: str
    splits: Mapping[str, tuple[str, ...]] = field(hash=False)  # split name -> sample content ids
    source: str
    license: str

    def __post_init__(self) -> None:
        if not self.id or not self.source or not self.license:
            raise InvariantViolation("DatasetSnapshot id, source and license are required")
        if not is_digest(self.content_hash):
            raise InvariantViolation("DatasetSnapshot.content_hash must be a sha256 digest")
        frozen = {k: tuple(v) for k, v in self.splits.items()}
        seen: dict[str, str] = {}
        for split, ids in frozen.items():
            if len(set(ids)) != len(ids):
                raise InvariantViolation(f"duplicate sample inside split {split!r}")
            for sid in ids:
                if sid in seen:
                    raise InvariantViolation(f"leakage: sample {sid!r} in splits {seen[sid]!r} and {split!r}")
                seen[sid] = split
        object.__setattr__(self, "splits", MappingProxyType(frozen))

    @property
    def split_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self.splits))
