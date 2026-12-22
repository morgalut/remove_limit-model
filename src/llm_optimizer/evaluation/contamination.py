"""Train/eval contamination check: exact normalized-hash and word n-gram overlap (spec section 14).

A positive finding sets ``contamination_detected``, a policy reject reason. The check is a
lower bound on contamination (paraphrases and translations are not detected).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..domain.canonical import digest_of

DEFAULT_NGRAM = 8
DEFAULT_OVERLAP_THRESHOLD = 0.5


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"\w+", text)


def _norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(_tokens(text)).encode("utf-8")).hexdigest()


def _ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


@dataclass(frozen=True)
class ContaminationFinding:
    eval_item_id: str
    kind: str  # "exact" | "ngram"
    overlap: float
    train_item_id: str | None = None


@dataclass(frozen=True)
class ContaminationReport:
    ngram: int
    threshold: float
    train_digest: str
    eval_digest: str
    n_train: int
    n_eval: int
    findings: tuple[ContaminationFinding, ...] = field(default_factory=tuple)

    @property
    def contaminated(self) -> bool:
        return bool(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ngram": self.ngram, "threshold": self.threshold, "train_digest": self.train_digest,
            "eval_digest": self.eval_digest, "n_train": self.n_train, "n_eval": self.n_eval,
            "contaminated": self.contaminated,
            "findings": [f.__dict__ for f in self.findings],
        }


def check_contamination(
    train_items: Mapping[str, str] | Iterable[tuple[str, str]],
    eval_items: Mapping[str, str] | Iterable[tuple[str, str]],
    *,
    ngram: int = DEFAULT_NGRAM,
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> ContaminationReport:
    """Compare every eval item (dev or holdout) against all training items.

    An eval item is contaminated if its normalized text hash equals a training item's, or if the
    fraction of its word n-grams that occur in the training corpus is >= ``threshold``.
    """
    if ngram < 1 or not 0 < threshold <= 1:
        raise ValueError("ngram must be >= 1 and 0 < threshold <= 1")
    train = sorted((dict(train_items) if not isinstance(train_items, Mapping) else train_items).items())
    evals = sorted((dict(eval_items) if not isinstance(eval_items, Mapping) else eval_items).items())
    exact: dict[str, str] = {}
    grams: dict[tuple[str, ...], str] = {}
    for tid, text in train:
        exact.setdefault(_norm_hash(text), tid)
        for g in _ngrams(_tokens(text), ngram):
            grams.setdefault(g, tid)
    findings: list[ContaminationFinding] = []
    for eid, text in evals:
        h = _norm_hash(text)
        if h in exact:
            findings.append(ContaminationFinding(eid, "exact", 1.0, exact[h]))
            continue
        eg = _ngrams(_tokens(text), ngram)
        if not eg:
            continue
        hits = [g for g in eg if g in grams]
        overlap = len(hits) / len(eg)
        if overlap >= threshold:
            src = sorted({grams[g] for g in hits})[0]
            findings.append(ContaminationFinding(eid, "ngram", round(overlap, 6), src))
    return ContaminationReport(
        ngram=ngram, threshold=threshold, train_digest=digest_of(train), eval_digest=digest_of(evals),
        n_train=len(train), n_eval=len(evals), findings=tuple(findings),
    )
