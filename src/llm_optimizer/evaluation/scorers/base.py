"""Scorer contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ...domain.errors import DomainError


class UnsupportedTask(DomainError):
    """The task kind / scorer is not supported; the result is recorded as 'unsupported', never scored."""


@dataclass(frozen=True)
class ScoreOutcome:
    score: float | None
    status: str = "scored"  # scored | unsupported | error
    critical_events: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Scorer(Protocol):
    scorer_id: str
    fixture_only: bool

    def score(self, task: Mapping[str, Any], output: str) -> ScoreOutcome: ...
