"""Evaluation gate decisions (spec sections 12, 14).

A PASS GateDecision is necessary but never sufficient for promotion: promotion additionally
requires an explicit human approval bound to the decision digest (``can_promote``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .artifacts import GateStatus
from .canonical import digest_of, is_digest
from .errors import InvariantViolation

METRIC_STATUSES: frozenset[str] = frozenset({"PASS", "FAIL", "INCONCLUSIVE", "REPORTED"})
GATE_STATUSES: frozenset[GateStatus] = frozenset({GateStatus.PASS, GateStatus.FAIL, GateStatus.INCONCLUSIVE})
APPROVER_ROLES: frozenset[str] = frozenset({"owner", "release_manager"})


@dataclass(frozen=True)
class MetricDecision:
    metric_id: str
    slice: str
    capability: str
    kind: str
    critical: bool
    status: str
    reason: str
    n_tasks: int = 0
    n_units: int = 0
    baseline_mean: float | None = None
    candidate_mean: float | None = None
    statistic: str | None = None
    point: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    threshold: float | None = None
    p_value: float | None = None
    p_holm: float | None = None

    def __post_init__(self) -> None:
        if self.status not in METRIC_STATUSES:
            raise InvariantViolation(f"unknown metric status {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in (
            "metric_id", "slice", "capability", "kind", "critical", "status", "reason", "n_tasks",
            "n_units", "baseline_mean", "candidate_mean", "statistic", "point", "ci_low", "ci_high",
            "threshold", "p_value", "p_holm")}


@dataclass(frozen=True)
class GateDecision:
    status: GateStatus
    stage: str
    candidate_id: str
    baseline_id: str
    evaluator_id: str
    policy_id: str
    policy_digest: str
    protocol_digest: str | None
    dataset_digest: str | None
    metric_decisions: tuple[MetricDecision, ...]
    reasons: tuple[str, ...]
    reject_reasons: tuple[str, ...]
    bootstrap: dict[str, Any]
    approval_required: bool = True
    # PASS != promotion. This is always False; see can_promote().
    promotion_allowed: bool = False

    def __post_init__(self) -> None:
        if self.status not in GATE_STATUSES:
            raise InvariantViolation(f"evaluation gate status must be PASS/FAIL/INCONCLUSIVE, got {self.status}")
        if self.promotion_allowed:
            raise InvariantViolation("a gate decision never allows promotion by itself")
        if self.approval_required is not True:
            raise InvariantViolation("approval is always required after an evaluation gate")
        if not is_digest(self.policy_digest):
            raise InvariantViolation("policy_digest must be pinned")
        if self.status is GateStatus.PASS and (self.reject_reasons or any(
                m.status in {"FAIL", "INCONCLUSIVE"} for m in self.metric_decisions)):
            raise InvariantViolation("PASS is incompatible with reject reasons or failing metrics")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value, "stage": self.stage, "candidate_id": self.candidate_id,
            "baseline_id": self.baseline_id, "evaluator_id": self.evaluator_id,
            "policy_id": self.policy_id, "policy_digest": self.policy_digest,
            "protocol_digest": self.protocol_digest, "dataset_digest": self.dataset_digest,
            "metric_decisions": [m.to_dict() for m in self.metric_decisions],
            "reasons": list(self.reasons), "reject_reasons": list(self.reject_reasons),
            "bootstrap": self.bootstrap, "approval_required": self.approval_required,
            "promotion_allowed": self.promotion_allowed,
        }

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


@dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    decision_digest: str
    approver_id: str
    approver_role: str


def can_promote(decision: GateDecision, approval: ApprovalRecord | None) -> bool:
    """Promotion requires a PASS decision AND a human approval bound to that exact decision.

    The evaluator can never approve its own decision.
    """
    if decision.status is not GateStatus.PASS or approval is None:
        return False
    return (
        bool(approval.approval_id)
        and approval.decision_digest == decision.digest
        and approval.approver_role in APPROVER_ROLES
        and approval.approver_id != decision.evaluator_id
    )
