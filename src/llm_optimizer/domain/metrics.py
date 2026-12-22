"""Metrics value objects (spec section 08 ScoreCard invariant: identical protocol and dataset).

Only the minimal contract needed by the registry lives here; scoring/statistics belong to S07.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .canonical import is_digest
from .errors import InvariantViolation


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    n: int
    higher_is_better: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise InvariantViolation("metric name required")
        if not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise InvariantViolation(f"metric {self.name!r} value must be finite")
        if self.n < 0:
            raise InvariantViolation("sample count must be >= 0")


@dataclass(frozen=True)
class ScoreCard:
    candidate_id: str
    baseline_id: str
    evaluator_id: str
    protocol_digest: str  # benchmark spec + scorer version
    dataset_digest: str
    results: tuple[MetricResult, ...]
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.baseline_id or not self.evaluator_id:
            raise InvariantViolation("candidate_id, baseline_id and evaluator_id are required")
        if not is_digest(self.protocol_digest) or not is_digest(self.dataset_digest):
            raise InvariantViolation("protocol_digest and dataset_digest must be sha256 digests")
        names = [r.name for r in self.results]
        if len(set(names)) != len(names):
            raise InvariantViolation("duplicate metric name")


def assert_comparable(a: ScoreCard, b: ScoreCard) -> None:
    """Two score cards are comparable only with the same protocol, dataset and evaluator."""
    if (a.protocol_digest, a.dataset_digest, a.evaluator_id) != (b.protocol_digest, b.dataset_digest, b.evaluator_id):
        raise InvariantViolation("score cards use different protocol, dataset or evaluator")
