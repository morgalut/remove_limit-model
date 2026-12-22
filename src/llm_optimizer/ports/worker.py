"""Port for executing one DAG node (stage S05). Real workers run out-of-process (spec section 08);
tests use in-process fakes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

from ..domain.dag import DagNode
from ..domain.errors import InvariantViolation, ReasonCode


@dataclass(frozen=True)
class NodeExecution:
    node: DagNode
    semantic_key: str
    upstream_digests: tuple[tuple[str, str], ...]  # (upstream node id, result digest), declared order
    attempt: int = 1
    fencing_token: int | None = None  # None when executed without the ledger (cache off / non-reusable)


@dataclass(frozen=True)
class WorkerOutcome:
    reason_code: ReasonCode
    payload: bytes | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.reason_code is ReasonCode.OK and self.payload is None:
            raise InvariantViolation("a successful outcome must carry a payload")
        if self.reason_code is not ReasonCode.OK and self.payload is not None:
            raise InvariantViolation("failed/partial work must not carry a publishable payload")


@runtime_checkable
class WorkerPort(Protocol):
    def run(self, execution: NodeExecution) -> WorkerOutcome: ...
