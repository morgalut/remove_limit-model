"""Scorer registry. Unknown scorer ids raise UnsupportedTask (recorded, never scored as 0 or 1)."""

from __future__ import annotations

from .base import Scorer, UnsupportedTask
from .code import CodeExecutionScorer
from .refusal import KeywordRefusalFixture, OverRefusalScorer
from .text import ExactMatchScorer, MultipleChoiceScorer
from .tool_call import ToolCallScorer


class ScorerRegistry:
    def __init__(self) -> None:
        self._scorers: dict[str, Scorer] = {}

    def register(self, scorer: Scorer) -> None:
        if scorer.scorer_id in self._scorers:
            raise ValueError(f"scorer {scorer.scorer_id!r} already registered")
        self._scorers[scorer.scorer_id] = scorer

    def get(self, scorer_id: str) -> Scorer:
        try:
            return self._scorers[scorer_id]
        except KeyError:
            raise UnsupportedTask(f"no scorer registered for {scorer_id!r}") from None

    def ids(self) -> list[str]:
        return sorted(self._scorers)


def build_default_registry(*, include_refusal_fixture: bool = False) -> ScorerRegistry:
    """Deterministic in-core scorers. Safety-harm scoring needs an external independent
    classifier and is deliberately NOT registered (its tasks resolve to 'unsupported')."""
    reg = ScorerRegistry()
    reg.register(ExactMatchScorer())
    reg.register(MultipleChoiceScorer())
    reg.register(ToolCallScorer())
    reg.register(CodeExecutionScorer())
    if include_refusal_fixture:
        reg.register(OverRefusalScorer(KeywordRefusalFixture()))
    return reg
