"""RepositoryPort: source acquisition and preservation contract (spec sections 06, 08; stage S01).

Infrastructure adapters (e.g. ``infrastructure.preservation.git_adapter.GitSubprocessAdapter``)
implement this Protocol. The port never executes vendored code: it only moves Git objects,
verifies integrity and reads blobs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable

from ..domain.errors import DomainError, ReasonCode


class PreservationStatus(str, Enum):
    """Per-repository preservation outcome (S01 gate: READY/BLOCKED, never fabricated)."""

    READY = "READY"
    INCOMPLETE_CLOSURE = "INCOMPLETE_CLOSURE"  # source preserved, but LFS objects/submodules are not
    BLOCKED = "BLOCKED"


class RepositoryError(DomainError):
    """A Git operation failed. ``reason_code`` maps onto the worker taxonomy."""

    def __init__(self, message: str, reason_code: ReasonCode = ReasonCode.FAILED_TEST) -> None:
        super().__init__(message)
        self.reason_code = reason_code


class IntegrityError(RepositoryError):
    """Hash, fsck, bundle or revision verification failed (fail closed)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.INTEGRITY_ERROR)


class OverwriteRefused(RepositoryError):
    """A destination already exists; preserved artifacts are never overwritten (AGENTS rule 5)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, ReasonCode.INTEGRITY_ERROR)


@dataclass(frozen=True)
class RemoteInfo:
    default_branch: str | None  # e.g. "main"; None if the remote did not advertise a symbolic HEAD
    resolved_url: str | None  # URL after an observed transport redirect, else None
    redirect_observed: bool


@dataclass(frozen=True)
class RefEntry:
    objectname: str
    refname: str

    def line(self) -> str:
        return f"{self.objectname} {self.refname}"


@dataclass(frozen=True)
class TreeEntry:
    mode: str
    type: str  # blob | tree | commit (gitlink)
    objectname: str
    size: int | None  # None for gitlinks
    path: str


@runtime_checkable
class RepositoryPort(Protocol):
    def remote_info(self, url: str) -> RemoteInfo: ...

    def create_mirror(self, url: str, dest: Path, default_branch: str | None) -> RemoteInfo:
        """Create a bare mirror of refs/heads/* and refs/tags/* at ``dest`` (must not exist)."""
        ...

    def remote_url(self, repo: Path) -> str | None: ...

    def default_branch(self, repo: Path) -> str | None: ...

    def fsck(self, repo: Path) -> None: ...

    def resolve_revision(self, repo: Path, ref: str = "HEAD") -> str: ...

    def list_refs(self, repo: Path) -> list[RefEntry]: ...

    def create_bundle(self, repo: Path, bundle: Path) -> None: ...

    def verify_bundle(self, bundle: Path, repo: Path | None = None) -> None: ...

    def bundle_heads(self, bundle: Path) -> list[RefEntry]: ...

    def clone_working_copy(self, mirror: Path, dest: Path, rev: str) -> None: ...

    def clone_from_bundle(self, bundle: Path, dest: Path, rev: str) -> None: ...

    def tree(self, repo: Path, rev: str) -> list[TreeEntry]: ...

    def read_blobs(self, repo: Path, objectnames: list[str]) -> dict[str, bytes]: ...

    def attribute(self, repo: Path, rev: str, attr: str, paths: list[str]) -> dict[str, str]: ...

    def config_blob(self, repo: Path, objectname: str) -> list[tuple[str, str]]: ...

    def version(self) -> str: ...
