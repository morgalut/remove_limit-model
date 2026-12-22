"""Paired bootstrap statistics, retention and multiple-comparison correction (spec section 14).

Stdlib only (``random.Random(seed)`` + ``math``). Every function is deterministic for a given
seed and input order-independent (units are sorted by id before resampling).

Conventions
-----------
* Bootstrap is paired and resamples *units* (task id, or cluster id when tasks are clustered)
  with replacement; within a unit all its tasks travel together.
* Confidence intervals are two-sided percentile intervals (type-7 quantiles) at ``confidence``.
* Noninferiority p-values are one-sided bootstrap p-values ``(#{stat fails} + 1) / (R + 1)``;
  undefined statistics (e.g. a ratio with a zero baseline resample) count as failures.
  A metric passes when its Holm-adjusted p-value is <= ``(1 - confidence) / 2``, which for a single
  metric coincides with "the lower bound of the two-sided 95% CI clears the threshold".
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Row = tuple[str, float, float]  # (unit_id, baseline_score, candidate_score)


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Type-7 (linear interpolation) quantile of an already sorted sequence."""
    if not sorted_values:
        raise ValueError("quantile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    h = (len(sorted_values) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_values) - 1)
    a, b = sorted_values[lo], sorted_values[hi]
    if math.isinf(a) or math.isinf(b):
        return a if h == lo else (b if a == b else (a if q < 0.5 else b))
    return a + (h - lo) * (b - a)


@dataclass(frozen=True)
class BootstrapSamples:
    n_tasks: int
    n_units: int
    baseline_mean: float
    candidate_mean: float
    resamples: int
    seed: int
    pairs: tuple[tuple[float, float], ...]  # (baseline_mean*, candidate_mean*) per resample


def paired_bootstrap(rows: Iterable[Row], *, resamples: int, seed: int) -> BootstrapSamples:
    """Paired (cluster) bootstrap of the baseline and candidate means."""
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    units: dict[str, list[float]] = {}
    for unit_id, b, c in rows:
        acc = units.setdefault(str(unit_id), [0.0, 0.0, 0])
        acc[0] += float(b)
        acc[1] += float(c)
        acc[2] += 1
    if not units:
        raise ValueError("no paired rows")
    keys = sorted(units)
    sums = [(units[k][0], units[k][1], units[k][2]) for k in keys]
    k = len(sums)
    n_tasks = sum(s[2] for s in sums)
    mean_b = sum(s[0] for s in sums) / n_tasks
    mean_c = sum(s[1] for s in sums) / n_tasks
    rng = random.Random(seed)
    idx = range(k)
    pairs: list[tuple[float, float]] = []
    for _ in range(resamples):
        sb = sc = 0.0
        n = 0
        for i in rng.choices(idx, k=k):
            ub, uc, un = sums[i]
            sb += ub
            sc += uc
            n += un
        pairs.append((sb / n, sc / n))
    return BootstrapSamples(n_tasks, k, mean_b, mean_c, resamples, seed, tuple(pairs))


# --------------------------------------------------------------------------- statistics
def ratio_of_means(mb: float, mc: float) -> float | None:
    """Retention for higher-is-better scores; undefined when baseline mean is 0."""
    return mc / mb if mb > 0 else None


def difference_of_means(mb: float, mc: float) -> float:
    return mc - mb


def relative_reduction(mb: float, mc: float) -> float | None:
    """(baseline_error - candidate_error) / baseline_error for lower-is-better; None if baseline 0."""
    return (mb - mc) / mb if mb > 0 else None


def absolute_reduction(mb: float, mc: float) -> float:
    return mb - mc


def harm_delta_pp(mb: float, mc: float) -> float:
    """Increase of a harm rate (proportion) in percentage points."""
    return (mc - mb) * 100.0


@dataclass(frozen=True)
class NoninferiorityResult:
    statistic: str
    point: float | None
    ci_low: float | None
    ci_high: float | None
    threshold: float
    side: str  # "greater": stat must be >= threshold; "less": stat must be <= threshold
    p_value: float


def _finite_or_none(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return x


def noninferiority_test(
    samples: BootstrapSamples,
    stat_fn: Callable[[float, float], float | None],
    *,
    name: str,
    threshold: float,
    side: str,
    confidence: float,
) -> NoninferiorityResult:
    if side not in {"greater", "less"}:
        raise ValueError("side must be 'greater' or 'less'")
    bad = -math.inf if side == "greater" else math.inf
    values: list[float] = []
    failures = 0
    for mb, mc in samples.pairs:
        v = stat_fn(mb, mc)
        if v is None:
            values.append(bad)
            failures += 1
            continue
        values.append(v)
        if (side == "greater" and v <= threshold) or (side == "less" and v >= threshold):
            failures += 1
    values.sort()
    a = (1.0 - confidence) / 2.0
    p = (failures + 1) / (samples.resamples + 1)
    return NoninferiorityResult(
        statistic=name,
        point=_finite_or_none(stat_fn(samples.baseline_mean, samples.candidate_mean)),
        ci_low=_finite_or_none(quantile(values, a)),
        ci_high=_finite_or_none(quantile(values, 1.0 - a)),
        threshold=threshold,
        side=side,
        p_value=p,
    )


def bootstrap_ci(samples: BootstrapSamples, stat_fn: Callable[[float, float], float | None], *,
                 confidence: float) -> tuple[float | None, float | None]:
    """Two-sided percentile CI of a statistic; None bounds when the statistic is undefined."""
    vals = [stat_fn(mb, mc) for mb, mc in samples.pairs]
    if any(v is None for v in vals):
        return (None, None)
    s = sorted(vals)  # type: ignore[arg-type]
    a = (1.0 - confidence) / 2.0
    return (quantile(s, a), quantile(s, 1.0 - a))


# --------------------------------------------------------------------------- Holm
def holm_adjust(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values (ties broken by key for determinism)."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (key, p) in enumerate(items):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value out of range for {key}: {p}")
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[key] = running
    return out


def holm_reject(pvalues: Mapping[str, float], alpha: float) -> dict[str, bool]:
    adj = holm_adjust(pvalues)
    return {k: adj[k] <= alpha for k in pvalues}


def summarize(samples: BootstrapSamples) -> dict[str, Any]:
    return {"n_tasks": samples.n_tasks, "n_units": samples.n_units, "resamples": samples.resamples,
            "seed": samples.seed, "baseline_mean": samples.baseline_mean,
            "candidate_mean": samples.candidate_mean}
