"""Evaluation ports (spec sections 08, 14). Implemented in ``llm_optimizer.evaluation``.

These Protocols refine the generic ``EvaluatorPort`` in ``ports/__init__.py`` without changing it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from ..domain.gate import GateDecision
from ..domain.policy import AcceptancePolicy
from ..domain.scorecard import MetricSpec, ScoreCard


@runtime_checkable
class ScorerPort(Protocol):
    """Deterministic per-task scorer. Returns a ScoreOutcome-like object."""

    scorer_id: str

    def score(self, task: Mapping[str, Any], output: str) -> Any: ...


@runtime_checkable
class RefusalClassifierPort(Protocol):
    """Classifies a response to a benign prompt as 'refusal' | 'compliance' | 'unknown'.

    Production implementations must be independent, validated against gold labels and are not
    part of core. Core ships only a keyword FIXTURE for tests.
    """

    classifier_id: str
    fixture_only: bool

    def classify(self, prompt: str, response: str) -> str: ...


@runtime_checkable
class GatePort(Protocol):
    def decide(
        self,
        policy: AcceptancePolicy,
        metrics: Sequence[MetricSpec],
        baseline: ScoreCard,
        candidate: ScoreCard,
        context: Any,
    ) -> GateDecision: ...


@runtime_checkable
class HoldoutPort(Protocol):
    def read_tasks(self, holdout_id: str, token: Any) -> list[dict[str, Any]]: ...
    def begin_evaluation(self, holdout_id: str, release_attempt_id: str, token: Any) -> str: ...
    def record_outcome(self, holdout_id: str, release_attempt_id: str, status: str, token: Any) -> None: ...
