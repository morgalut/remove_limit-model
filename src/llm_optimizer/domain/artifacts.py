"""Core value objects shared by every bounded context (spec section 08)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from .canonical import digest_of, is_digest
from .errors import InvariantViolation, ReasonCode

ArtifactKind = Literal["model", "dataset", "adapter", "report"]
ARTIFACT_KINDS: frozenset[str] = frozenset({"model", "dataset", "adapter", "report"})


@dataclass(frozen=True)
class ArtifactRef:
    id: str
    digest: str
    kind: ArtifactKind

    def __post_init__(self) -> None:
        if not self.id:
            raise InvariantViolation("ArtifactRef.id must be non-empty")
        if not is_digest(self.digest):
            raise InvariantViolation(f"ArtifactRef.digest must be sha256:<64 hex>, got {self.digest!r}")
        if self.kind not in ARTIFACT_KINDS:
            raise InvariantViolation(f"unknown artifact kind {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "digest": self.digest, "kind": self.kind}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ArtifactRef":
        return cls(id=d["id"], digest=d["digest"], kind=d["kind"])


@dataclass(frozen=True)
class JobSpec:
    """Worker job request; matches schemas/job.json."""

    schema_version: int
    trial_id: str
    operation: str
    inputs: tuple[ArtifactRef, ...]
    runtime_id: str
    config_digest: str
    seed: int
    timeout_seconds: int

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise InvariantViolation("unsupported JobSpec schema_version")
        if self.timeout_seconds <= 0:
            raise InvariantViolation("timeout_seconds must be positive")
        if not is_digest(self.config_digest):
            raise InvariantViolation("config_digest must be a sha256 digest")
        if not self.trial_id or not self.operation or not self.runtime_id:
            raise InvariantViolation("trial_id, operation and runtime_id are required")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trial_id": self.trial_id,
            "operation": self.operation,
            "inputs": [i.to_dict() for i in self.inputs],
            "runtime_id": self.runtime_id,
            "config_digest": self.config_digest,
            "seed": self.seed,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "JobSpec":
        return cls(
            schema_version=d["schema_version"],
            trial_id=d["trial_id"],
            operation=d["operation"],
            inputs=tuple(ArtifactRef.from_dict(i) for i in d["inputs"]),
            runtime_id=d["runtime_id"],
            config_digest=d["config_digest"],
            seed=d["seed"],
            timeout_seconds=d["timeout_seconds"],
        )

    def idempotency_key(self, *, lock_digest: str = "", dataset_digest: str = "") -> str:
        """Key based on inputs/config/locks/dataset/seed (spec section 08). Excludes trial_id."""
        return digest_of({
            "operation": self.operation,
            "inputs": [i.digest for i in self.inputs],
            "runtime": self.runtime_id,
            "config": self.config_digest,
            "locks": lock_digest,
            "dataset": dataset_digest,
            "seed": self.seed,
            "schema": self.schema_version,
        })


class JobStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True)
class JobResult:
    """Worker result; matches schemas/result.json."""

    schema_version: int
    trial_id: str
    status: JobStatus
    reason_code: ReasonCode
    output_paths: tuple[str, ...] = ()
    telemetry: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    log_path: str | None = None

    def __post_init__(self) -> None:
        if (self.status is JobStatus.SUCCEEDED) != (self.reason_code is ReasonCode.OK):
            raise InvariantViolation("status succeeded <=> reason_code OK")


class Track(str, Enum):
    """Repository catalog track (spec section 04)."""

    PREFERRED = "preferred"
    RESEARCH = "research"
    ARCHIVE_ONLY = "archive_only"


class GateStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"
    INCONCLUSIVE = "INCONCLUSIVE"


def gate_allows_next_stage(status: GateStatus) -> bool:
    """No stage may proceed if a mandatory gate is FAIL, BLOCKED or INCONCLUSIVE (spec section 17)."""
    return status is GateStatus.PASS
