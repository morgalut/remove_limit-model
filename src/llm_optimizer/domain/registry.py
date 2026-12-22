"""Governance bounded context (spec sections 08, 13): Approval, ActivePointer, Promotion, AuditEvent.

Promotion is a compare-and-swap on a named active pointer guarded by ``expected_generation``;
it requires an approved Approval for the candidate that references gate evidence.
Originals are never deleted: promotion and restore only move the pointer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .errors import DomainError, InvariantViolation, PolicyViolation

DEFAULT_POINTER = "active_model"


class StaleGenerationError(DomainError):
    """expected_generation did not match the pointer's current generation (lost CAS race)."""

    def __init__(self, pointer: str, expected: int, actual: int) -> None:
        super().__init__(f"pointer {pointer!r}: expected generation {expected}, current is {actual}")
        self.pointer = pointer
        self.expected = expected
        self.actual = actual


class PromotionRejected(PolicyViolation):
    pass


class NotFoundError(DomainError):
    pass


class ApprovalDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"


class PointerAction(str, Enum):
    INITIALIZE = "initialize"
    PROMOTE = "promote"
    RESTORE = "restore"


@dataclass(frozen=True)
class Approval:
    approval_id: str
    candidate_id: str
    approver: str
    decision: ApprovalDecision
    gates_evidence_ref: str  # reference to the 'gates_passed' evidence (e.g. evidence/.../gates.json#sha256)
    policy_id: str

    def __post_init__(self) -> None:
        for name in ("approval_id", "candidate_id", "approver", "policy_id"):
            if not getattr(self, name):
                raise InvariantViolation(f"Approval.{name} is required")
        if not isinstance(self.decision, ApprovalDecision):
            object.__setattr__(self, "decision", ApprovalDecision(self.decision))
        if self.decision is ApprovalDecision.APPROVED and not self.gates_evidence_ref:
            raise InvariantViolation("an approval requires a gates_passed evidence reference")


@dataclass(frozen=True)
class ActivePointer:
    name: str
    artifact_id: str
    generation: int

    def __post_init__(self) -> None:
        if not self.name or not self.artifact_id or self.generation < 1:
            raise InvariantViolation("ActivePointer requires name, artifact_id and generation >= 1")


@dataclass(frozen=True)
class Promotion:
    promotion_id: str
    pointer_name: str
    action: PointerAction
    artifact_id: str
    previous_artifact_id: str | None
    expected_generation: int
    new_generation: int
    approval_id: str | None
    evidence_ref: str | None
    actor: str

    def __post_init__(self) -> None:
        if self.new_generation != self.expected_generation + 1:
            raise InvariantViolation("new_generation must be expected_generation + 1")


def check_promotion(*, pointer_name: str, current: ActivePointer | None, candidate_id: str,
                    expected_generation: int, approval: Approval | None, evidence_ref: str | None) -> int:
    """Pure promotion rule; returns the new generation or raises. Called inside the DB transaction."""
    actual = current.generation if current else 0
    if expected_generation != actual:
        raise StaleGenerationError(pointer_name, expected_generation, actual)
    if approval is None:
        raise PromotionRejected("promotion requires an approval record")
    if approval.decision is not ApprovalDecision.APPROVED:
        raise PromotionRejected(f"approval {approval.approval_id} is not 'approved'")
    if approval.candidate_id != candidate_id:
        raise PromotionRejected(f"approval {approval.approval_id} is for a different candidate")
    if not (evidence_ref or approval.gates_evidence_ref):
        raise PromotionRejected("promotion requires gates_passed evidence")
    if current is not None and current.artifact_id == candidate_id:
        raise PromotionRejected("candidate is already active")
    return actual + 1


def check_restore(*, pointer_name: str, current: ActivePointer | None, target_id: str,
                  expected_generation: int, history: set[str]) -> int:
    actual = current.generation if current else 0
    if expected_generation != actual:
        raise StaleGenerationError(pointer_name, expected_generation, actual)
    if current is None:
        raise PromotionRejected(f"pointer {pointer_name!r} has never been set; nothing to restore")
    if target_id not in history:
        raise PromotionRejected(f"artifact {target_id} was never active on {pointer_name!r}")
    if target_id == current.artifact_id:
        raise PromotionRejected("target is already active")
    return actual + 1


@dataclass(frozen=True)
class AuditEvent:
    event_id: int
    event_uuid: str
    ts: str
    actor: str
    action: str
    entity_type: str
    entity_id: str
    payload: Mapping[str, Any] = field(default_factory=dict, hash=False)
    prev_hash: str = ""
    event_hash: str = ""
