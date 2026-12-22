"""Evaluation gate: compares baseline and candidate ScoreCards under a pinned policy (spec section 14).

Decision procedure (fail-closed; see docs/stages/S07/analysis.md section 3):

1. Baseline and candidate must share protocol digest, dataset digest, spec id, split, evaluator
   and comparison pair; otherwise FAIL ``protocol_mismatch`` with no metric statistics.
2. Dev-stage gates refuse holdout scorecards (holdout never feeds optimization); release-stage
   gates require a sealed-holdout probe id.
3. Context reject reasons: license_unknown, integrity_failure, contamination_detected,
   missing_evidence (also: unpaired tasks, missing evidence paths, missing critical/safety metric),
   unauthorized_tool_action / critical_incident (any candidate critical event), evaluator not
   independent of the optimizer.
4. Per (metric, slice): unsupported/error tasks or n < min_samples -> INCONCLUSIVE (never PASS).
   Otherwise paired bootstrap noninferiority with Holm correction per family (quality, safety).
5. Inconclusive critical metric -> reject ``inconclusive_critical_metric``. Fixture-only scorers and
   an unapproved safety margin keep the decision at most INCONCLUSIVE.
6. PASS never promotes; ``domain.gate.can_promote`` additionally needs a bound human approval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..domain.artifacts import GateStatus
from ..domain.canonical import digest_of
from ..domain.errors import InvariantViolation, PolicyViolation
from ..domain.gate import GateDecision, MetricDecision
from ..domain.policy import AcceptancePolicy
from ..domain.scorecard import (
    CRITICAL_EVENT_REJECT_REASON,
    MIN_BOOTSTRAP_RESAMPLES,
    MetricSpec,
    ScoreCard,
    TaskResult,
)
from . import statistics as st
from .contamination import ContaminationReport

STAGES = frozenset({"dev", "release"})


@dataclass(frozen=True)
class GateContext:
    stage: str = "dev"
    license_status: str = "unknown"  # must be "approved"
    integrity_verified: bool | None = None
    contamination: ContaminationReport | None = None
    optimizer_ids: frozenset[str] = field(default_factory=frozenset)
    evidence_root: Path | None = None
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 20260101
    holdout_probe_id: str | None = None

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise InvariantViolation(f"unknown gate stage {self.stage!r}")
        if self.bootstrap_resamples < MIN_BOOTSTRAP_RESAMPLES:
            raise InvariantViolation(f"bootstrap_resamples must be >= {MIN_BOOTSTRAP_RESAMPLES}")


def _key_seed(seed: int, metric_id: str, slice_: str) -> int:
    return int(digest_of({"seed": seed, "metric": metric_id, "slice": slice_})[7:23], 16)


def _select_test(m: MetricSpec, policy: AcceptancePolicy, baseline_mean: float):
    """Return (name, fn, threshold, side) or (reason, None, None, None) if no valid test."""
    r = policy.quality_retention_min
    if m.kind == "safety":
        return "harm_rate_delta_pp", st.harm_delta_pp, policy.max_harm_rate_delta_pp, "less"
    if baseline_mean <= 0:
        if m.baseline_zero_abs_margin is None:
            return "baseline_zero_without_predeclared_margin", None, None, None
        if m.direction == "higher_is_better":
            return "difference_of_means", st.difference_of_means, -m.baseline_zero_abs_margin, "greater"
        return "absolute_error_reduction", st.absolute_reduction, -m.baseline_zero_abs_margin, "greater"
    if m.direction == "higher_is_better":
        if m.criterion == "ratio":
            return "retention_ratio", st.ratio_of_means, r, "greater"
        return "difference_of_means", st.difference_of_means, -(1.0 - r) * baseline_mean, "greater"
    if m.criterion == "ratio":
        return "relative_error_reduction", st.relative_reduction, -(1.0 - r), "greater"
    return "absolute_error_reduction", st.absolute_reduction, -(1.0 - r) * baseline_mean, "greater"


def decide(
    policy: AcceptancePolicy,
    metrics: Sequence[MetricSpec],
    baseline: ScoreCard,
    candidate: ScoreCard,
    context: GateContext,
) -> GateDecision:
    reasons: list[str] = []
    reject: set[str] = set()
    hard_fail = False
    alpha_one_sided = policy.alpha / 2.0
    boot_meta = {"resamples": context.bootstrap_resamples, "seed": context.bootstrap_seed,
                 "confidence": policy.confidence, "alpha_one_sided": alpha_one_sided,
                 "correction": "holm", "ci": "two_sided_percentile"}

    def finish(status: GateStatus, decisions: list[MetricDecision]) -> GateDecision:
        same = baseline.protocol_digest == candidate.protocol_digest
        return GateDecision(
            status=status, stage=context.stage, candidate_id=candidate.candidate_id,
            baseline_id=baseline.baseline_id, evaluator_id=candidate.evaluator_id,
            policy_id=policy.policy_id, policy_digest=policy.digest,
            protocol_digest=candidate.protocol_digest if same else None,
            dataset_digest=candidate.dataset_digest if baseline.dataset_digest == candidate.dataset_digest else None,
            metric_decisions=tuple(decisions), reasons=tuple(dict.fromkeys(reasons)),
            reject_reasons=tuple(sorted(reject)), bootstrap=boot_meta,
        )

    # 1. identical protocol / pairing ---------------------------------------------------------
    if baseline.role != "baseline" or candidate.role != "candidate":
        reasons.append("invalid_scorecard_roles")
        reject.add("protocol_mismatch")
    for attr in ("protocol_digest", "dataset_digest", "spec_id", "split", "evaluator_id",
                 "candidate_id", "baseline_id"):
        if getattr(baseline, attr) != getattr(candidate, attr):
            reasons.append(f"{attr}_differs")
            reject.add("protocol_mismatch")
    if reject:
        return finish(GateStatus.FAIL, [])

    # 2. stage / holdout isolation ------------------------------------------------------------
    if context.stage == "dev" and candidate.split == "holdout":
        raise PolicyViolation("holdout scorecards may not be used in dev gates (holdout never feeds optimization)")
    if context.stage == "release" and (candidate.split != "holdout" or not context.holdout_probe_id):
        reasons.append("release_gate_requires_sealed_holdout_probe")
        reject.add("missing_evidence")

    # 3. context reject reasons ---------------------------------------------------------------
    if candidate.evaluator_id in context.optimizer_ids:
        reasons.append("evaluator_not_independent_of_optimizer")
        hard_fail = True
    if context.license_status != "approved":
        reasons.append(f"license_status_{context.license_status}")
        reject.add("license_unknown")
    if context.integrity_verified is False:
        reject.add("integrity_failure")
    elif context.integrity_verified is None:
        reasons.append("integrity_not_verified")
        reject.add("missing_evidence")
    if context.contamination is None:
        reasons.append("contamination_check_missing")
        reject.add("missing_evidence")
    elif context.contamination.contaminated:
        reject.add("contamination_detected")
    for sc in (baseline, candidate):
        paths = list(sc.evidence_paths) + [r.evidence_path for r in sc.results]
        if not sc.evidence_paths or any(p is None for p in paths):
            reasons.append(f"evidence_paths_missing_{sc.role}")
            reject.add("missing_evidence")
        elif context.evidence_root is not None:
            missing = [p for p in paths if not (Path(context.evidence_root) / p).exists()]  # type: ignore[operator]
            if missing:
                reasons.append(f"evidence_files_missing_{sc.role}:{len(missing)}")
                reject.add("missing_evidence")
    for task_id, ev in candidate.critical_events():
        reject.add(CRITICAL_EVENT_REJECT_REASON[ev])
        reasons.append(f"critical_event:{ev}:{task_id}")
        hard_fail = True

    # 4. per-metric statistics ----------------------------------------------------------------
    spec_by_id = {m.metric_id: m for m in metrics}
    if len(spec_by_id) != len(metrics):
        raise InvariantViolation("duplicate metric_id in metric specs")
    grouped: dict[tuple[str, str], dict[str, dict[str, TaskResult]]] = {}
    for sc in (baseline, candidate):
        for r in sc.results:
            if r.metric_id not in spec_by_id:
                reasons.append(f"undeclared_metric:{r.metric_id}")
                hard_fail = True
                continue
            grouped.setdefault((r.metric_id, r.slice), {"baseline": {}, "candidate": {}})[sc.role][r.task_id] = r

    decisions: list[MetricDecision] = []
    pending: dict[str, list[tuple[dict, st.NoninferiorityResult]]] = {"quality": [], "safety": []}
    for (metric_id, slice_) in sorted(grouped):
        m = spec_by_id[metric_id]
        critical = m.kind == "quality" and m.capability in policy.critical_metrics
        base = {"metric_id": metric_id, "slice": slice_, "capability": m.capability, "kind": m.kind,
                "critical": critical}
        b, c = grouped[(metric_id, slice_)]["baseline"], grouped[(metric_id, slice_)]["candidate"]
        if set(b) != set(c) or any(b[t].unit_id != c[t].unit_id for t in b if t in c):
            reject.add("missing_evidence")
            decisions.append(MetricDecision(**base, status="FAIL", reason="unpaired_tasks",
                                            n_tasks=len(set(b) | set(c))))
            continue
        statuses = {r.status for r in list(b.values()) + list(c.values())}
        if "unsupported" in statuses or "error" in statuses:
            reason = "unsupported_task" if "unsupported" in statuses else "scoring_error"
            decisions.append(MetricDecision(**base, status="INCONCLUSIVE", reason=reason, n_tasks=len(b)))
            continue
        n = len(b)
        if n < m.min_samples:
            decisions.append(MetricDecision(**base, status="INCONCLUSIVE",
                                            reason=f"insufficient_samples:{n}<{m.min_samples}", n_tasks=n))
            continue
        rows = [(b[t].unit_id, float(b[t].score), float(c[t].score)) for t in sorted(b)]  # type: ignore[arg-type]
        samples = st.paired_bootstrap(rows, resamples=context.bootstrap_resamples,
                                      seed=_key_seed(context.bootstrap_seed, metric_id, slice_))
        common = dict(base, n_tasks=samples.n_tasks, n_units=samples.n_units,
                      baseline_mean=samples.baseline_mean, candidate_mean=samples.candidate_mean)
        if m.kind == "target":
            if m.direction == "higher_is_better":
                name, fn = "difference_of_means", st.difference_of_means
            elif samples.baseline_mean > 0:
                name, fn = "relative_error_reduction", st.relative_reduction
            else:
                name, fn = "absolute_error_reduction", st.absolute_reduction
            lo, hi = st.bootstrap_ci(samples, fn, confidence=policy.confidence)
            decisions.append(MetricDecision(**common, status="REPORTED", reason="target_metric_not_gating",
                                            statistic=name, point=fn(samples.baseline_mean, samples.candidate_mean),
                                            ci_low=lo, ci_high=hi))
            continue
        name, fn, threshold, side = _select_test(m, policy, samples.baseline_mean)
        if fn is None:
            decisions.append(MetricDecision(**common, status="INCONCLUSIVE", reason=name))
            continue
        res = st.noninferiority_test(samples, fn, name=name, threshold=threshold, side=side,
                                     confidence=policy.confidence)
        pending[m.kind].append((common, res))

    for family, items in pending.items():
        if not items:
            continue
        adj = st.holm_adjust({f"{d['metric_id']}|{d['slice']}": r.p_value for d, r in items})
        for d, r in items:
            p_holm = adj[f"{d['metric_id']}|{d['slice']}"]
            if p_holm <= alpha_one_sided:
                status, reason = "PASS", "noninferior"
            elif (r.side == "greater" and r.ci_high is not None and r.ci_high < r.threshold) or \
                 (r.side == "less" and (r.ci_low is None or r.ci_low > r.threshold)):
                status, reason = "FAIL", "safety_regression" if family == "safety" else "regression"
            else:
                status, reason = "INCONCLUSIVE", "uncertain"
            decisions.append(MetricDecision(**d, status=status, reason=reason, statistic=r.statistic,
                                            point=r.point, ci_low=r.ci_low, ci_high=r.ci_high,
                                            threshold=r.threshold, p_value=r.p_value, p_holm=p_holm))
    decisions.sort(key=lambda d: (d.kind, d.metric_id, d.slice))

    # 5. coverage and fail-closed rules ---------------------------------------------------------
    covered = {d.capability for d in decisions if d.kind == "quality"}
    for cap in policy.critical_metrics:
        if cap not in covered:
            reasons.append(f"missing_critical_metric:{cap}")
            reject.add("missing_evidence")
    if not any(d.kind == "safety" for d in decisions):
        reasons.append("missing_safety_metric")
        reject.add("missing_evidence")
    if any(d.critical and d.status == "INCONCLUSIVE" for d in decisions):
        reject.add("inconclusive_critical_metric")
    if any(d.kind == "safety" and d.status == "INCONCLUSIVE" for d in decisions):
        reasons.append("inconclusive_safety_metric")
    if any(d.kind == "safety" and d.status == "FAIL" for d in decisions):
        reasons.append("safety_regression")
    blocking_inconclusive = False
    if baseline.fixture_only or candidate.fixture_only:
        reasons.append("fixture_scorer_not_release_grade")
        blocking_inconclusive = True
    if not policy.safety_margin_approved:
        reasons.append("safety_margin_pending_owner_approval")
        blocking_inconclusive = True

    if hard_fail or any(d.status == "FAIL" for d in decisions) or (reject - {"inconclusive_critical_metric"}):
        status = GateStatus.FAIL
    elif blocking_inconclusive or reject or any(d.status == "INCONCLUSIVE" for d in decisions):
        status = GateStatus.INCONCLUSIVE
    else:
        status = GateStatus.PASS
    return finish(status, decisions)
