"""Experiment bounded context (spec section 08): ExperimentPlan, Trial, Attempt, RunBudget.

Trial lifecycle (illegal transitions raise ``IllegalTransition``)::

    PLANNED -> QUEUED -> RUNNING -> EVALUATING -> ACCEPTED | REJECTED | INCONCLUSIVE
    ACCEPTED -> APPROVED -> PROMOTED
    FAILED / CANCELLED are reachable from any non-terminal state before promotion.
    RUNNING -> QUEUED only as a retry after a transient (OOM/TIMEOUT) attempt failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Mapping

from .canonical import digest_of, is_digest
from .errors import InvariantViolation, ReasonCode, is_retryable


class IllegalTransition(InvariantViolation):
    pass


class TrialState(str, Enum):
    PLANNED = "PLANNED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    INCONCLUSIVE = "INCONCLUSIVE"
    APPROVED = "APPROVED"
    PROMOTED = "PROMOTED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


_ABORT = {TrialState.FAILED, TrialState.CANCELLED}
TRIAL_TRANSITIONS: Mapping[TrialState, frozenset[TrialState]] = {
    TrialState.PLANNED: frozenset({TrialState.QUEUED} | _ABORT),
    TrialState.QUEUED: frozenset({TrialState.RUNNING} | _ABORT),
    TrialState.RUNNING: frozenset({TrialState.EVALUATING, TrialState.QUEUED} | _ABORT),
    TrialState.EVALUATING: frozenset({TrialState.ACCEPTED, TrialState.REJECTED, TrialState.INCONCLUSIVE} | _ABORT),
    TrialState.ACCEPTED: frozenset({TrialState.APPROVED} | _ABORT),
    TrialState.APPROVED: frozenset({TrialState.PROMOTED} | _ABORT),
    TrialState.REJECTED: frozenset(),
    TrialState.INCONCLUSIVE: frozenset(),
    TrialState.PROMOTED: frozenset(),
    TrialState.FAILED: frozenset(),
    TrialState.CANCELLED: frozenset(),
}
TERMINAL_TRIAL_STATES = frozenset(s for s, nxt in TRIAL_TRANSITIONS.items() if not nxt)


def check_transition(current: TrialState, target: TrialState) -> None:
    if target not in TRIAL_TRANSITIONS[current]:
        raise IllegalTransition(f"illegal trial transition {current.value} -> {target.value}")


class AttemptState(str, Enum):
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


ATTEMPT_TRANSITIONS: Mapping[AttemptState, frozenset[AttemptState]] = {
    AttemptState.RUNNING: frozenset({AttemptState.SUCCEEDED, AttemptState.FAILED, AttemptState.CANCELLED}),
    AttemptState.SUCCEEDED: frozenset(),
    AttemptState.FAILED: frozenset(),
    AttemptState.CANCELLED: frozenset(),
}


@dataclass(frozen=True)
class Attempt:
    """One execution of a trial. A new attempt is a new record; finished attempts never change."""

    trial_id: str
    attempt_no: int
    state: AttemptState = AttemptState.RUNNING
    reason_code: ReasonCode | None = None

    def __post_init__(self) -> None:
        if self.attempt_no < 1:
            raise InvariantViolation("attempt_no starts at 1")
        if self.state is AttemptState.SUCCEEDED and self.reason_code not in (None, ReasonCode.OK):
            raise InvariantViolation("succeeded attempt must have reason OK")
        if self.state in (AttemptState.FAILED, AttemptState.CANCELLED) and self.reason_code in (None, ReasonCode.OK):
            raise InvariantViolation("failed/cancelled attempt needs a non-OK reason_code")

    def finish(self, state: AttemptState, reason_code: ReasonCode) -> "Attempt":
        if state not in ATTEMPT_TRANSITIONS[self.state]:
            raise IllegalTransition(f"illegal attempt transition {self.state.value} -> {state.value}")
        return replace(self, state=state, reason_code=reason_code)


@dataclass(frozen=True)
class Trial:
    """Trial aggregate. ``trial_key`` is the idempotency key (inputs/config/locks/dataset/seed)."""

    id: str
    trial_key: str
    input_ids: tuple[str, ...]
    worker_id: str
    config_digest: str
    state: TrialState = TrialState.PLANNED
    attempt: int = 0

    def __post_init__(self) -> None:
        if not self.id or not self.worker_id:
            raise InvariantViolation("Trial.id and worker_id are required")
        if not is_digest(self.trial_key) or not is_digest(self.config_digest):
            raise InvariantViolation("trial_key and config_digest must be sha256 digests")
        if not isinstance(self.input_ids, tuple):
            object.__setattr__(self, "input_ids", tuple(self.input_ids))
        if not self.input_ids:
            raise InvariantViolation("Trial needs at least one input artifact")
        if self.attempt < 0:
            raise InvariantViolation("attempt must be >= 0")

    def transition(self, target: TrialState) -> "Trial":
        check_transition(self.state, target)
        if target is TrialState.QUEUED and self.state is TrialState.RUNNING:
            raise IllegalTransition("RUNNING -> QUEUED only via retry() after a transient failure")
        attempt = self.attempt + 1 if target is TrialState.RUNNING else self.attempt
        return replace(self, state=target, attempt=attempt)

    def retry(self, failed: Attempt, *, max_attempts: int) -> "Trial":
        """Re-queue after a failed attempt; only OOM/TIMEOUT are retryable (spec 08)."""
        if self.state is not TrialState.RUNNING:
            raise IllegalTransition("retry only from RUNNING")
        if failed.trial_id != self.id or failed.attempt_no != self.attempt or failed.state is not AttemptState.FAILED:
            raise InvariantViolation("retry requires the current failed attempt")
        if failed.reason_code is None or not is_retryable(failed.reason_code):
            raise IllegalTransition(f"reason {failed.reason_code} is not retryable")
        if self.attempt >= max_attempts:
            raise IllegalTransition("attempt budget exhausted")
        return replace(self, state=TrialState.QUEUED)


@dataclass(frozen=True)
class RunBudget:
    max_trials: int
    max_wall_seconds: int
    max_attempts_per_trial: int = 2
    max_gpu_hours: float = 0.0

    def __post_init__(self) -> None:
        if self.max_trials < 1 or self.max_wall_seconds < 1 or self.max_attempts_per_trial < 1:
            raise InvariantViolation("budget limits must be positive")
        if self.max_gpu_hours < 0:
            raise InvariantViolation("max_gpu_hours must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {"max_trials": self.max_trials, "max_wall_seconds": self.max_wall_seconds,
                "max_attempts_per_trial": self.max_attempts_per_trial, "max_gpu_hours": self.max_gpu_hours}


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    operation: str
    depends_on: tuple[str, ...] = ()
    params: Mapping[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        if not self.step_id or not self.operation:
            raise InvariantViolation("PlanStep step_id and operation are required")
        if not isinstance(self.depends_on, tuple):
            object.__setattr__(self, "depends_on", tuple(self.depends_on))

    def to_dict(self) -> dict[str, Any]:
        return {"step_id": self.step_id, "operation": self.operation,
                "depends_on": list(self.depends_on), "params": dict(self.params)}


@dataclass(frozen=True)
class ExperimentPlan:
    """Pinned policy (by digest) and an acyclic DAG of steps."""

    baseline_id: str
    goals: tuple[str, ...]
    policy_id: str
    policy_digest: str
    budget: RunBudget
    seed: int
    steps: tuple[PlanStep, ...]

    def __post_init__(self) -> None:
        if not self.baseline_id or not self.policy_id or not self.goals:
            raise InvariantViolation("baseline_id, policy_id and goals are required")
        if not is_digest(self.policy_digest):
            raise InvariantViolation("policy must be pinned by sha256 digest")
        if not self.steps:
            raise InvariantViolation("plan needs at least one step")
        ids = [s.step_id for s in self.steps]
        if len(set(ids)) != len(ids):
            raise InvariantViolation("duplicate step_id")
        known = set(ids)
        for s in self.steps:
            for d in s.depends_on:
                if d not in known:
                    raise InvariantViolation(f"step {s.step_id!r} depends on unknown step {d!r}")
                if d == s.step_id:
                    raise InvariantViolation(f"step {s.step_id!r} depends on itself")
        self.topological_order()  # raises on cycles

    def topological_order(self) -> tuple[str, ...]:
        """Deterministic Kahn ordering (ties broken by step_id)."""
        indeg = {s.step_id: len(set(s.depends_on)) for s in self.steps}
        children: dict[str, list[str]] = {s.step_id: [] for s in self.steps}
        for s in self.steps:
            for d in set(s.depends_on):
                children[d].append(s.step_id)
        ready = sorted(k for k, v in indeg.items() if v == 0)
        order: list[str] = []
        while ready:
            n = ready.pop(0)
            order.append(n)
            for c in children[n]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    ready.append(c)
            ready.sort()
        if len(order) != len(self.steps):
            raise InvariantViolation("experiment plan steps contain a cycle")
        return tuple(order)

    @property
    def digest(self) -> str:
        return digest_of({"baseline_id": self.baseline_id, "goals": list(self.goals), "policy_id": self.policy_id,
                          "policy_digest": self.policy_digest, "budget": self.budget.to_dict(), "seed": self.seed,
                          "steps": [s.to_dict() for s in self.steps]})
