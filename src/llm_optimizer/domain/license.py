"""License decisions and observations (spec section 06 'Licenses and SBOM').

Two strictly separate concepts:

* ``ObservedLicense`` — what a heuristic scanner saw in a file. Evidence only; it never grants
  anything and is never promoted to a decision automatically.
* ``LicenseDecision`` — what an authorized human reviewer decided. Unknown / pending blocks
  packaging and execution (fail closed). AGPL/LGPL/GPL and mixed-license components require a
  legal review reference before they can be approved.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from .errors import InvariantViolation, PolicyViolation, ReasonCode


class LicenseDecisionStatus(str, Enum):
    PENDING = "pending"
    APPROVED_PRIVATE_USE = "approved_private_use"
    APPROVED_REDISTRIBUTION = "approved_redistribution"
    BLOCKED = "blocked"


APPROVED = frozenset({LicenseDecisionStatus.APPROVED_PRIVATE_USE, LicenseDecisionStatus.APPROVED_REDISTRIBUTION})

# Families whose distribution / network-access obligations need legal review (spec section 06).
LEGAL_REVIEW_FAMILIES = ("AGPL-", "LGPL-", "GPL-")
# Identifiers that indicate restrictions on use rather than only on distribution.
RESTRICTED_USE_MARKERS = ("-NC", "NonCommercial")

# Reviewer identities that are never acceptable: decisions are not made by automation.
_FORBIDDEN_REVIEWERS = {"auto", "automatic", "scanner", "heuristic", "system", "claude", "codex", "agent"}


def requires_legal_review(spdx_ids: tuple[str, ...] | list[str]) -> bool:
    """AGPL/LGPL/GPL, non-commercial, unknown or multiple licenses require legal review."""
    ids = [s for s in spdx_ids if s]
    if not ids or any(s in {"NOASSERTION", "UNKNOWN"} for s in ids):
        return True
    if len(set(ids)) > 1:  # mixed licensing (e.g. Unsloth: component-level review)
        return True
    return any(s.startswith(LEGAL_REVIEW_FAMILIES) or any(m in s for m in RESTRICTED_USE_MARKERS) for s in ids)


@dataclass(frozen=True)
class ObservedLicense:
    """A license file seen by the scanner. ``evidence`` is always 'observed' (never a decision)."""

    path: str  # relative to scanned root
    sha256: str  # hex of file bytes
    size_bytes: int
    spdx_candidates: tuple[str, ...]  # heuristic; ('NOASSERTION',) if nothing matched
    evidence: str = "observed"

    def __post_init__(self) -> None:
        if self.evidence != "observed":
            raise InvariantViolation("ObservedLicense.evidence must be 'observed'")
        if not self.spdx_candidates:
            raise InvariantViolation("spdx_candidates must contain at least NOASSERTION")

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size_bytes": self.size_bytes,
                "spdx_candidates": list(self.spdx_candidates), "evidence": self.evidence}


@dataclass(frozen=True)
class LicenseDecision:
    """Human license decision for one component (repo_id or normalized package name)."""

    component: str
    status: LicenseDecisionStatus
    spdx_ids: tuple[str, ...] = ()
    reviewer: str | None = None
    rationale: str | None = None
    decided_at: str | None = None  # ISO-8601
    legal_review_ref: str | None = None
    license_file_sha256: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.component:
            raise InvariantViolation("component is required")
        if not isinstance(self.status, LicenseDecisionStatus):
            raise InvariantViolation("status must be a LicenseDecisionStatus")
        if self.status is LicenseDecisionStatus.PENDING:
            if self.reviewer or self.decided_at:
                raise InvariantViolation(f"{self.component}: a pending decision has no reviewer/decided_at")
            return
        if not self.reviewer or not self.rationale or not self.decided_at:
            raise InvariantViolation(f"{self.component}: non-pending decisions need reviewer, rationale and decided_at")
        if self.reviewer.strip().lower() in _FORBIDDEN_REVIEWERS:
            raise InvariantViolation(f"{self.component}: reviewer {self.reviewer!r} is not a human authority")
        if self.status in APPROVED:
            if not self.spdx_ids:
                raise InvariantViolation(f"{self.component}: approval must name the reviewed license(s)")
            if requires_legal_review(self.spdx_ids) and not self.legal_review_ref:
                raise InvariantViolation(
                    f"{self.component}: {list(self.spdx_ids)} requires legal_review_ref before approval")

    @classmethod
    def pending(cls, component: str) -> "LicenseDecision":
        return cls(component=component, status=LicenseDecisionStatus.PENDING)

    @property
    def legal_review_required(self) -> bool:
        return requires_legal_review(self.spdx_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component, "status": self.status.value, "spdx_ids": list(self.spdx_ids),
            "reviewer": self.reviewer, "rationale": self.rationale, "decided_at": self.decided_at,
            "legal_review_ref": self.legal_review_ref, "license_file_sha256": list(self.license_file_sha256),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LicenseDecision":
        return cls(
            component=d["component"], status=LicenseDecisionStatus(d["status"]),
            spdx_ids=tuple(d.get("spdx_ids", ())), reviewer=d.get("reviewer"), rationale=d.get("rationale"),
            decided_at=d.get("decided_at"), legal_review_ref=d.get("legal_review_ref"),
            license_file_sha256=tuple(d.get("license_file_sha256", ())),
        )


def allows_execution(decision: LicenseDecision | None) -> bool:
    return decision is not None and decision.status in APPROVED


def allows_packaging(decision: LicenseDecision | None, *, redistribution: bool) -> bool:
    """Private wheelhouse packaging needs any approval; redistribution needs approved_redistribution."""
    if decision is None:
        return False
    if redistribution:
        return decision.status is LicenseDecisionStatus.APPROVED_REDISTRIBUTION
    return decision.status in APPROVED


@dataclass(frozen=True)
class LicenseGateResult:
    allowed: bool
    reason_code: ReasonCode
    blocked_components: tuple[str, ...]

    def raise_if_blocked(self) -> None:
        if not self.allowed:
            raise PolicyViolation(f"{self.reason_code.value}: license not approved for {list(self.blocked_components)}")


def evaluate_license_gate(components: list[str] | tuple[str, ...], decisions: dict[str, LicenseDecision],
                          *, purpose: str) -> LicenseGateResult:
    """Fail-closed gate for an executable profile ('execution'), a private wheelhouse ('packaging')
    or a distribution ('redistribution'). Missing decision == unknown == blocked."""
    if purpose not in {"execution", "packaging", "redistribution"}:
        raise ValueError(f"unknown purpose {purpose!r}")
    blocked = []
    for c in components:
        d = decisions.get(c)
        ok = (allows_execution(d) if purpose == "execution"
              else allows_packaging(d, redistribution=(purpose == "redistribution")))
        if not ok:
            blocked.append(c)
    return LicenseGateResult(allowed=not blocked,
                             reason_code=ReasonCode.OK if not blocked else ReasonCode.LICENSE_BLOCKED,
                             blocked_components=tuple(sorted(blocked)))
