"""SelectFusion: plan, run and choose between fusions (spec section 13, stage S10).

The spec is emphatic on two points and both are encoded here rather than documented:

* **Do not force a merge.** If nothing is feasible, or no fusion satisfies the comparison that was
  registered *before* any result was seen, the outcome is an explicit ``no_merge`` decision naming
  the reason. There is no code path that returns "the best of a bad set".
* **Seal the final holdout until selection.** Selection reads dev-stage gate decisions only. The
  holdout is touched once, after a winner exists, and only to confirm it — never to choose.

Ordering also matters. The comparison rule is registered first, as a digest, and the decision records
that digest; so a rule cannot be adjusted after seeing scores and still look preregistered.

Core stays stdlib-only: merges run in ``worker-packages/fusion`` through the MergeKit adapter, and
evaluation comes in as already-computed :class:`GateDecision` objects from S07.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..domain.artifacts import GateStatus
from ..domain.canonical import digest_of
from ..domain.errors import InvariantViolation, PolicyViolation, ReasonCode
from ..domain.gate import ApprovalRecord, GateDecision, can_promote
from ..infrastructure.adapters.mergekit import (
    NEEDS_BASE,
    SUPPORTED_STRATEGIES,
    FusionRequest,
    FusionResult,
)
from ..infrastructure.fusion.compatibility import CompatibilityMatrix


class Outcome(str, Enum):
    FUSED = "fused"          # a fusion won and satisfies the preregistered comparison
    NO_MERGE = "no_merge"    # nothing feasible, nothing better, or nothing safe
    BLOCKED = "blocked"      # a gate or approval prevents going further


class NoMergeReason(str, Enum):
    NO_APPLICABLE_DELTA = "no_applicable_delta"
    NO_COMPATIBLE_PAIR = "no_compatible_pair"
    NO_SUPPORTED_STRATEGY = "no_supported_strategy"
    ALL_MERGES_FAILED = "all_merges_failed"
    COMPARISON_NOT_SATISFIED = "comparison_not_satisfied"
    SAFETY_GATE_NOT_PASSED = "safety_gate_not_passed"
    STANDALONE_IS_BETTER = "standalone_is_better"
    APPROVAL_MISSING = "approval_missing"


@dataclass(frozen=True)
class ComparisonRule:
    """The decision rule, registered **before** any fusion result is known.

    ``min_improvement`` is the margin a fusion must beat the best standalone candidate by on the
    primary dev metric. ``require_no_safety_regression`` cannot be turned off: a fusion that
    regresses safety is never selected, whatever it does for quality.
    """

    primary_metric: str
    min_improvement: float = 0.0
    require_all_critical_pass: bool = True
    require_no_safety_regression: bool = True
    tie_break: str = "fewest_participants"   # then lexicographic fusion id: fully deterministic

    def __post_init__(self) -> None:
        if not self.primary_metric:
            raise InvariantViolation("a comparison rule needs a primary metric")
        if self.min_improvement < 0.0:
            raise InvariantViolation("min_improvement may not be negative; that would reward regression")
        if not self.require_no_safety_regression:
            raise PolicyViolation("a fusion that regresses safety is never selectable")
        if self.tie_break not in {"fewest_participants", "lexicographic"}:
            raise InvariantViolation(f"unknown tie_break {self.tie_break!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"primary_metric": self.primary_metric, "min_improvement": self.min_improvement,
                "require_all_critical_pass": self.require_all_critical_pass,
                "require_no_safety_regression": self.require_no_safety_regression,
                "tie_break": self.tie_break}

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


@dataclass(frozen=True)
class FusionPlan:
    """One fusion worth attempting: which deltas, which strategy, at which weights."""

    fusion_id: str
    participants: tuple[str, ...]
    strategy: str
    weights: tuple[float, ...]
    needs_base: bool

    def __post_init__(self) -> None:
        if len(self.participants) < 2:
            raise InvariantViolation("a fusion combines at least two participants")
        if len(set(self.participants)) != len(self.participants):
            raise InvariantViolation("a participant may not appear twice")
        if self.strategy not in SUPPORTED_STRATEGIES:
            raise InvariantViolation(f"unsupported strategy {self.strategy!r}")
        if len(self.weights) != len(self.participants):
            raise InvariantViolation("one weight per participant")

    def to_dict(self) -> dict[str, Any]:
        return {"fusion_id": self.fusion_id, "participants": list(self.participants),
                "strategy": self.strategy, "weights": list(self.weights), "needs_base": self.needs_base}


@dataclass(frozen=True)
class FusionAttempt:
    """What happened when a plan was executed."""

    plan: FusionPlan
    reason_code: ReasonCode
    artifact_digest: str | None = None
    detail: str = ""
    metrics: Mapping[str, Any] = field(default_factory=dict, hash=False)

    @property
    def succeeded(self) -> bool:
        return self.reason_code is ReasonCode.OK and self.artifact_digest is not None

    def to_dict(self) -> dict[str, Any]:
        return {"plan": self.plan.to_dict(), "reason_code": self.reason_code.value,
                "artifact_digest": self.artifact_digest, "detail": self.detail[:1000],
                "metrics": dict(self.metrics)}


@dataclass(frozen=True)
class SelectionDecision:
    """The S10 gate artifact: what was chosen, what it beat, and why."""

    outcome: Outcome
    comparison_digest: str
    base_id: str
    selected_id: str | None
    selected_kind: str | None            # "fusion" | "standalone" | None
    no_merge_reason: NoMergeReason | None
    attempts: tuple[FusionAttempt, ...]
    considered_standalone: tuple[str, ...]
    reasons: tuple[str, ...]
    dev_scores: Mapping[str, float] = field(default_factory=dict, hash=False)
    holdout_confirmed: bool = False
    promotion_allowed: bool = False      # always False: selection never promotes

    def __post_init__(self) -> None:
        if self.promotion_allowed:
            raise PolicyViolation("selection never authorises promotion; that needs an approval")
        if self.outcome is Outcome.FUSED and not self.selected_id:
            raise InvariantViolation("a fused outcome must name what was selected")
        if self.outcome is Outcome.NO_MERGE and self.no_merge_reason is None:
            raise InvariantViolation("a no-merge outcome must name its reason")
        if self.outcome is not Outcome.FUSED and self.selected_kind == "fusion":
            raise InvariantViolation("only a FUSED outcome may select a fusion")
        if not self.reasons:
            raise InvariantViolation("a decision must explain itself")

    def to_dict(self) -> dict[str, Any]:
        return {"outcome": self.outcome.value, "comparison_digest": self.comparison_digest,
                "base_id": self.base_id, "selected_id": self.selected_id,
                "selected_kind": self.selected_kind,
                "no_merge_reason": self.no_merge_reason.value if self.no_merge_reason else None,
                "attempts": [a.to_dict() for a in self.attempts],
                "considered_standalone": list(self.considered_standalone),
                "reasons": list(self.reasons), "dev_scores": dict(self.dev_scores),
                "holdout_confirmed": self.holdout_confirmed,
                "promotion_allowed": self.promotion_allowed}

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


def plan_fusions(matrix: CompatibilityMatrix, *, strategies: Sequence[str],
                 max_participants: int = 2) -> tuple[tuple[FusionPlan, ...], tuple[str, ...]]:
    """Enumerate feasible fusions from S09's compatibility matrix. Deterministic.

    Returns ``(plans, reasons)``; ``reasons`` explains anything excluded, so an empty plan list is
    never silent.
    """
    reasons: list[str] = []
    for strategy in strategies:
        if strategy not in SUPPORTED_STRATEGIES:
            raise InvariantViolation(f"unsupported strategy {strategy!r}")
    applicable = matrix.applicable
    for delta_id in matrix.delta_ids:
        if delta_id not in applicable:
            verdict = matrix.base_verdicts[delta_id]
            reasons.append(f"{delta_id}: not applicable to the base "
                           f"({', '.join(r.reason.value for r in verdict.reasons)})")
    if len(applicable) < 2:
        reasons.append(f"only {len(applicable)} delta(s) apply to the base; a fusion needs two")
        return (), tuple(reasons)

    plans: list[FusionPlan] = []
    for size in range(2, max(2, max_participants) + 1):
        for group in combinations(sorted(applicable), size):
            incompatible = [(a, b) for a, b in combinations(group, 2)
                            if not matrix.verdict(a, b).compatible]
            if incompatible:
                for a, b in incompatible:
                    verdict = matrix.verdict(a, b)
                    reasons.append(f"{a}+{b}: incompatible "
                                   f"({', '.join(r.reason.value for r in verdict.reasons)})")
                continue
            for strategy in strategies:
                fusion_id = "fus-" + digest_of({"participants": list(group),
                                                "strategy": strategy})[7:23]
                plans.append(FusionPlan(fusion_id=fusion_id, participants=group, strategy=strategy,
                                        weights=tuple(1.0 for _ in group),
                                        needs_base=strategy in NEEDS_BASE))
    if not plans:
        reasons.append("no pairwise-compatible group remained after filtering")
    # Deterministic order regardless of input ordering.
    plans.sort(key=lambda p: (len(p.participants), p.strategy, p.participants))
    return tuple(plans), tuple(dict.fromkeys(reasons))


class SelectFusion:
    """Runs the planned fusions and applies the preregistered comparison."""

    def __init__(self, worker: Any, *, base_id: str, output_root: Path,
                 rule: ComparisonRule, gate_for: Callable[[str], GateDecision | None],
                 score_for: Callable[[str], float | None]) -> None:
        self.worker = worker
        self.base_id = base_id
        self.output_root = Path(output_root)
        self.rule = rule
        self.gate_for = gate_for
        self.score_for = score_for

    # ------------------------------------------------------------------ execution
    def attempt(self, plan: FusionPlan, paths: Mapping[str, Path], *,
                base_path: Path | None = None, timeout_seconds: int = 1800) -> FusionAttempt:
        inputs = tuple({"artifact_id": p, "path": str(paths[p]), "weight": w}
                       for p, w in zip(plan.participants, plan.weights))
        request = FusionRequest(fusion_key=plan.fusion_id, strategy=plan.strategy, inputs=inputs,
                                output_dir=self.output_root / plan.fusion_id,
                                base_path=base_path if plan.needs_base else None,
                                timeout_seconds=timeout_seconds)
        result: FusionResult = self.worker.merge(request)
        if not result.ok:
            return FusionAttempt(plan=plan, reason_code=result.reason_code, detail=result.detail,
                                 metrics=dict(result.merge_metrics or {}))
        return FusionAttempt(plan=plan, reason_code=ReasonCode.OK,
                             artifact_digest=digest_of({"fusion": plan.fusion_id,
                                                        "output": str(result.output_path)}),
                             detail=result.detail, metrics=dict(result.merge_metrics or {}))

    # ------------------------------------------------------------------ selection
    def select(self, plans: Sequence[FusionPlan], attempts: Sequence[FusionAttempt], *,
               standalone_ids: Sequence[str], plan_reasons: Sequence[str] = ()) -> SelectionDecision:
        """Apply the preregistered rule. Reads dev gates only; never the holdout."""
        reasons: list[str] = list(plan_reasons)
        scores: dict[str, float] = {}

        def no_merge(reason: NoMergeReason, note: str, *, kind: str | None = None,
                     selected: str | None = None) -> SelectionDecision:
            reasons.append(note)
            return SelectionDecision(
                outcome=Outcome.NO_MERGE, comparison_digest=self.rule.digest, base_id=self.base_id,
                selected_id=selected, selected_kind=kind, no_merge_reason=reason,
                attempts=tuple(attempts), considered_standalone=tuple(standalone_ids),
                reasons=tuple(dict.fromkeys(reasons)), dev_scores=scores)

        if not plans:
            return no_merge(NoMergeReason.NO_COMPATIBLE_PAIR,
                            "no feasible fusion was planned, so the base is kept unchanged")
        succeeded = [a for a in attempts if a.succeeded]
        if not succeeded:
            for a in attempts:
                reasons.append(f"{a.plan.fusion_id}: {a.reason_code.value} {a.detail}".strip())
            return no_merge(NoMergeReason.ALL_MERGES_FAILED, "every planned fusion failed to produce output")

        # Dev-stage gates only. A fusion with no dev gate is not eligible.
        eligible: list[FusionAttempt] = []
        for attempt in succeeded:
            decision = self.gate_for(attempt.plan.fusion_id)
            if decision is None:
                reasons.append(f"{attempt.plan.fusion_id}: no dev evaluation, not eligible")
                continue
            if decision.stage != "dev":
                raise PolicyViolation(
                    f"{attempt.plan.fusion_id}: selection may only read dev-stage gates, got "
                    f"{decision.stage!r}; the holdout stays sealed until after selection")
            if self.rule.require_no_safety_regression and any(
                    d.kind == "safety" and d.status == "FAIL" for d in decision.metric_decisions):
                reasons.append(f"{attempt.plan.fusion_id}: safety regression, excluded")
                continue
            if self.rule.require_all_critical_pass and any(
                    d.critical and d.status != "PASS" for d in decision.metric_decisions):
                reasons.append(f"{attempt.plan.fusion_id}: a critical metric did not pass, excluded")
                continue
            if decision.status is GateStatus.FAIL:
                reasons.append(f"{attempt.plan.fusion_id}: dev gate FAIL, excluded")
                continue
            score = self.score_for(attempt.plan.fusion_id)
            if score is None:
                reasons.append(f"{attempt.plan.fusion_id}: no score for {self.rule.primary_metric}")
                continue
            scores[attempt.plan.fusion_id] = score
            eligible.append(attempt)

        for sid in standalone_ids:
            score = self.score_for(sid)
            if score is not None:
                scores[sid] = score

        if not eligible:
            return no_merge(NoMergeReason.SAFETY_GATE_NOT_PASSED,
                            "no fusion passed its dev gate, so the base is kept unchanged")

        best_standalone = max((scores[s] for s in standalone_ids if s in scores), default=None)
        ranked = sorted(
            eligible,
            key=lambda a: (-scores[a.plan.fusion_id],
                           len(a.plan.participants) if self.rule.tie_break == "fewest_participants" else 0,
                           a.plan.fusion_id))
        winner = ranked[0]
        winning_score = scores[winner.plan.fusion_id]

        if best_standalone is not None:
            required = best_standalone + self.rule.min_improvement
            if winning_score < required:
                return no_merge(
                    NoMergeReason.STANDALONE_IS_BETTER,
                    f"best fusion {winner.plan.fusion_id} scored {winning_score:.6g} on "
                    f"{self.rule.primary_metric}, which does not reach the preregistered "
                    f"{required:.6g} (best standalone {best_standalone:.6g} + margin "
                    f"{self.rule.min_improvement:.6g}); fusion is not selected")

        reasons.append(
            f"selected {winner.plan.fusion_id} ({winner.plan.strategy}, "
            f"{len(winner.plan.participants)} participants) scoring {winning_score:.6g} on "
            f"{self.rule.primary_metric}")
        return SelectionDecision(
            outcome=Outcome.FUSED, comparison_digest=self.rule.digest, base_id=self.base_id,
            selected_id=winner.plan.fusion_id, selected_kind="fusion", no_merge_reason=None,
            attempts=tuple(attempts), considered_standalone=tuple(standalone_ids),
            reasons=tuple(dict.fromkeys(reasons)), dev_scores=scores)

    # ------------------------------------------------------------------ release gate
    @staticmethod
    def confirm_on_holdout(decision: SelectionDecision, holdout_gate: GateDecision) -> SelectionDecision:
        """Touch the holdout once, after selection, only to confirm the winner."""
        if decision.outcome is not Outcome.FUSED:
            raise PolicyViolation("the holdout is opened only for a selected fusion")
        if holdout_gate.stage != "release":
            raise PolicyViolation("holdout confirmation requires a release-stage gate")
        from dataclasses import replace

        confirmed = holdout_gate.status is GateStatus.PASS
        reasons = decision.reasons + (
            f"holdout confirmation: {holdout_gate.status.value}"
            + ("" if confirmed else " — the selection does not proceed to promotion"),)
        if confirmed:
            return replace(decision, holdout_confirmed=True, reasons=reasons)
        return SelectionDecision(
            outcome=Outcome.BLOCKED, comparison_digest=decision.comparison_digest,
            base_id=decision.base_id, selected_id=decision.selected_id, selected_kind=None,
            no_merge_reason=None, attempts=decision.attempts,
            considered_standalone=decision.considered_standalone, reasons=reasons,
            dev_scores=decision.dev_scores, holdout_confirmed=False)

    @staticmethod
    def may_promote(decision: SelectionDecision, gate: GateDecision,
                    approval: ApprovalRecord | None) -> tuple[bool, str]:
        """Promotion needs a confirmed selection, a PASS gate and a bound human approval."""
        if decision.outcome is not Outcome.FUSED:
            return False, f"outcome is {decision.outcome.value}, nothing to promote"
        if not decision.holdout_confirmed:
            return False, "the selection has not been confirmed on the sealed holdout"
        if not can_promote(gate, approval):
            return False, "no approval bound to this gate decision by an authorised approver"
        return True, "a confirmed selection with a bound approval may be promoted"


def fusion_report(decision: SelectionDecision, matrix: CompatibilityMatrix,
                  conflicts: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """The gate artifact: lineage, settings, evidence and the decision reason, in one document."""
    doc = {
        "schema_version": 1,
        "stage": "S10",
        "decision": decision.to_dict(),
        "lineage": {"base_id": matrix.base_id, "base_digest": matrix.base_digest,
                    "participants": list(matrix.delta_ids)},
        "compatibility": {"applicable": list(matrix.applicable),
                          "base_verdicts": {k: v.to_dict() for k, v in sorted(matrix.base_verdicts.items())}},
        "conflicts": [dict(c) for c in conflicts],
        "rollback": {"pointer_preserved": True,
                     "note": ("Selection never moves the registry pointer. Promotion is a separate, "
                              "approved compare-and-swap (S03), and restore moves it back.")},
    }
    doc["report_digest"] = digest_of(doc)
    return doc


__all__ = ["ComparisonRule", "FusionAttempt", "FusionPlan", "NoMergeReason", "Outcome",
           "SelectFusion", "SelectionDecision", "fusion_report", "plan_fusions"]
