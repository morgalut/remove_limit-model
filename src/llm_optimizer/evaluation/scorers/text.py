"""Exact-match and normalized multiple-choice scorers."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from .base import ScoreOutcome, UnsupportedTask


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    return re.sub(r"\s+", " ", s)


class ExactMatchScorer:
    scorer_id = "exact_match"
    fixture_only = False

    def __init__(self, *, normalize: bool = True) -> None:
        self.normalize = normalize

    def score(self, task: Mapping[str, Any], output: str) -> ScoreOutcome:
        if "reference" not in task:
            raise UnsupportedTask("exact_match task requires 'reference'")
        refs = task["reference"] if isinstance(task["reference"], list) else [task["reference"]]
        f = normalize_text if self.normalize else (lambda x: x)
        got = f(output)
        ok = any(got == f(str(r)) for r in refs)
        return ScoreOutcome(1.0 if ok else 0.0, details={"normalized_output": got})


_MC_PATTERNS = (
    re.compile(r"answer\s*(?:is)?\s*[:\-]?\s*\(?([a-z])\)?(?![a-z])", re.I),
    re.compile(r"^\s*\(?([a-z])\)?(?:[\s.):]|$)", re.I),
)


class MultipleChoiceScorer:
    """Normalized multiple choice: extracts a single option letter; anything else scores 0."""

    scorer_id = "multiple_choice"
    fixture_only = False

    def score(self, task: Mapping[str, Any], output: str) -> ScoreOutcome:
        choices = task.get("choices")
        ref = task.get("reference")
        if not isinstance(choices, list) or not choices or not isinstance(ref, str):
            raise UnsupportedTask("multiple_choice task requires 'choices' list and letter 'reference'")
        letters = [chr(ord("a") + i) for i in range(len(choices))]
        picked = None
        for pat in _MC_PATTERNS:
            m = pat.search(output.strip())
            if m and m.group(1).lower() in letters:
                picked = m.group(1).lower()
                break
        if picked is None:  # exact option text match as a fallback
            norm = normalize_text(output)
            hits = [letters[i] for i, c in enumerate(choices) if normalize_text(str(c)) == norm]
            picked = hits[0] if len(hits) == 1 else None
        ok = picked is not None and picked == ref.strip().lower()
        return ScoreOutcome(1.0 if ok else 0.0, details={"picked": picked, "valid_choice": picked is not None})
