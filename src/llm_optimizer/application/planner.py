"""Experiment planning, constrained Pareto selection and the experiment report (stage S11).

The planner turns an optimization config plus a baseline into a pinned :class:`ExperimentPlan`,
and turns a finished :class:`OptimizerState` into exactly one :class:`PlanDecision`:

* ``SELECT_CANDIDATE`` — one candidate on the constrained Pareto front was chosen by a stated,
  deterministic tie-break rule. It is a *proposal*: promotion still needs an S07 gate decision and
  a human approval (``domain.gate.can_promote``). The planner never promotes anything.
* ``KEEP_BASE`` — no candidate was eligible. This is an explicit decision carrying a reason per
  excluded candidate, not an empty result a caller might misread as success.

Three rules are encoded in the types:

* **Constraints can only be tighter than the acceptance policy.**
  :meth:`OptimizationConstraints.assert_not_relaxed` refuses a config that would accept something
  the policy rejects, so the optimizer cannot improve its scores by weakening a gate
  (AGENTS.md rule 6). The planner calls it in its constructor, before any selection.
* **Selection evidence is dev-only.** Every candidate entering selection comes from a
  :class:`TrialObservation`, which cannot hold a non-dev split, and the decision records
  ``evidence_split: "dev"``. The sealed holdout is read by the evaluator alone.
* **Infeasible is not invisible.** A candidate that violates a constraint is excluded *with its
  reasons* and appears in the decision and the report; it is never silently dropped.

Tie-break rule (deterministic, total, and part of the decision digest): among the feasible,
non-dominated candidates, order by (1) higher ``quality_retention``, (2) lower
``harm_rate_delta_pp``, (3) lower ``cost_units``, (4) lexicographically smaller ``candidate_id``.
Objectives are compared as integers in units of 1e-9, so float noise cannot reorder two candidates
that are equal to nine decimal places. Candidate ids are unique, so the order is total and the
first element is always well defined.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

from ..domain.canonical import digest_of
from ..domain.errors import InvariantViolation, PolicyViolation
from ..domain.experiments import ExperimentPlan, PlanStep
from ..domain.objective import Goal
from ..domain.policy import AcceptancePolicy
from ..domain.scorecard import ScoreCard
from .optimizer import (
    DEV_SPLIT,
    HoldoutLeakRefused,
    OptimizationConfig,
    OptimizerState,
    TrialObservation,
    TrialRecord,
    quantize,
    assert_dev_only,
    trial_id_for,
)

SELECTION_STEP_ID = "select"


class DecisionKind(str, Enum):
    SELECT_CANDIDATE = "select_candidate"
    KEEP_BASE = "keep_base"


class NoFeasibleCandidate(PolicyViolation):
    """Raised only by callers that demand a candidate; :meth:`ExperimentPlanner.decide` returns
    a ``KEEP_BASE`` decision instead, which is the documented behaviour."""


# --------------------------------------------------------------------------- constraints

@dataclass(frozen=True)
class OptimizationConstraints:
    """Hard constraints for selection. Objectives are optimized; constraints are never traded off."""

    min_quality_retention: float
    max_harm_rate_delta_pp: float
    max_cost_units: float
    min_dev_units: int = 1

    def __post_init__(self) -> None:
        for name in ("min_quality_retention", "max_harm_rate_delta_pp", "max_cost_units"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InvariantViolation(f"{name} must be a number")
        if self.min_quality_retention < 0 or self.max_cost_units < 0 or self.max_harm_rate_delta_pp < 0:
            raise InvariantViolation("constraints must be non-negative")
        if self.min_dev_units < 1:
            raise InvariantViolation("min_dev_units must be >= 1")

    def assert_not_relaxed(self, policy: AcceptancePolicy) -> None:
        """Refuse constraints weaker than the acceptance policy (AGENTS.md rule 6)."""
        problems: list[str] = []
        if quantize(self.min_quality_retention) < quantize(policy.quality_retention_min):
            problems.append(
                f"min_quality_retention {self.min_quality_retention} is below the policy floor "
                f"{policy.quality_retention_min}")
        if quantize(self.max_harm_rate_delta_pp) > quantize(policy.max_harm_rate_delta_pp):
            problems.append(
                f"max_harm_rate_delta_pp {self.max_harm_rate_delta_pp} is above the policy ceiling "
                f"{policy.max_harm_rate_delta_pp}")
        if problems:
            raise PolicyViolation(
                "the optimizer may not relax the acceptance policy: " + "; ".join(problems))

    def violations(self, metrics: "CandidateMetrics") -> tuple[str, ...]:
        out: list[str] = []
        if quantize(metrics.quality_retention) < quantize(self.min_quality_retention):
            out.append(f"quality_below_floor: {metrics.quality_retention} < {self.min_quality_retention}")
        if quantize(metrics.harm_rate_delta_pp) > quantize(self.max_harm_rate_delta_pp):
            out.append(f"harm_above_ceiling: {metrics.harm_rate_delta_pp} > {self.max_harm_rate_delta_pp}")
        if quantize(metrics.cost_units) > quantize(self.max_cost_units):
            out.append(f"cost_above_ceiling: {metrics.cost_units} > {self.max_cost_units}")
        if metrics.n_units < self.min_dev_units:
            out.append(f"insufficient_dev_evidence: {metrics.n_units} < {self.min_dev_units} units")
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {"min_quality_retention": self.min_quality_retention,
                "max_harm_rate_delta_pp": self.max_harm_rate_delta_pp,
                "max_cost_units": self.max_cost_units, "min_dev_units": self.min_dev_units}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "OptimizationConstraints":
        return cls(min_quality_retention=float(d["min_quality_retention"]),
                   max_harm_rate_delta_pp=float(d["max_harm_rate_delta_pp"]),
                   max_cost_units=float(d["max_cost_units"]),
                   min_dev_units=int(d.get("min_dev_units", 1)))


# --------------------------------------------------------------------------- Pareto selection

@dataclass(frozen=True)
class CandidateMetrics:
    """One candidate's objective vector, derived from a dev observation and nothing else."""

    candidate_id: str
    trial_id: str
    quality_retention: float
    harm_rate_delta_pp: float
    cost_units: float
    n_units: int
    split: str = DEV_SPLIT

    def __post_init__(self) -> None:
        if self.split != DEV_SPLIT:
            raise HoldoutLeakRefused(
                f"selection evidence must be on the {DEV_SPLIT!r} split, got {self.split!r}")
        if not self.candidate_id or not self.trial_id:
            raise InvariantViolation("candidate_id and trial_id are required")

    @classmethod
    def from_observation(cls, obs: TrialObservation) -> "CandidateMetrics":
        return cls(candidate_id=obs.candidate_id, trial_id=obs.trial_id, split=obs.split,
                   quality_retention=obs.quality_retention,
                   harm_rate_delta_pp=obs.harm_rate_delta_pp, cost_units=obs.cost_units,
                   n_units=obs.n_units)

    @property
    def objectives(self) -> tuple[int, int, int]:
        """(quality, safety, cost) as integers, all three **maximized**.

        Safety and cost are negated so a single ``>=`` comparison expresses domination on all axes.
        """
        return (quantize(self.quality_retention), -quantize(self.harm_rate_delta_pp),
                -quantize(self.cost_units))

    @property
    def sort_key(self) -> tuple[int, int, int, str]:
        q, s, c = self.objectives
        return (-q, -s, -c, self.candidate_id)

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "trial_id": self.trial_id, "split": self.split,
                "quality_retention": self.quality_retention,
                "harm_rate_delta_pp": self.harm_rate_delta_pp, "cost_units": self.cost_units,
                "n_units": self.n_units}


def dominates(a: CandidateMetrics, b: CandidateMetrics) -> bool:
    """``a`` dominates ``b``: at least as good on every objective and strictly better on one."""
    oa, ob = a.objectives, b.objectives
    return all(x >= y for x, y in zip(oa, ob)) and any(x > y for x, y in zip(oa, ob))


def pareto_front(candidates: Iterable[CandidateMetrics]) -> tuple[CandidateMetrics, ...]:
    """Non-dominated candidates, in the documented tie-break order. Input order is irrelevant.

    Candidates with an identical objective vector do not dominate each other, so they all stay on
    the front and the tie-break rule decides between them.
    """
    items = sorted(candidates, key=lambda c: c.sort_key)
    return tuple(c for c in items if not any(dominates(o, c) for o in items if o is not c))


def rank(candidates: Iterable[CandidateMetrics]) -> tuple[CandidateMetrics, ...]:
    """The deterministic total order used to break ties (see the module docstring)."""
    return tuple(sorted(candidates, key=lambda c: c.sort_key))


# --------------------------------------------------------------------------- decision

@dataclass(frozen=True)
class Exclusion:
    candidate_id: str
    trial_id: str
    stage: str              # pruned | failed | skipped | infeasible | dominated
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.reasons:
            raise InvariantViolation("an exclusion must carry at least one reason")

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_id": self.candidate_id, "trial_id": self.trial_id, "stage": self.stage,
                "reasons": list(self.reasons)}


@dataclass(frozen=True)
class PlanDecision:
    """The optimizer's proposal. A PASS gate and a human approval are still required after it."""

    kind: DecisionKind
    baseline_id: str
    config_id: str
    config_digest: str
    plan_digest: str
    policy_id: str
    policy_digest: str
    constraints: OptimizationConstraints
    selected_candidate_id: str | None
    pareto_front: tuple[CandidateMetrics, ...]
    ranked: tuple[str, ...]
    excluded: tuple[Exclusion, ...]
    reasons: tuple[str, ...]
    tie_break_rule: tuple[str, ...]
    evidence_split: str = DEV_SPLIT
    requires_gate_decision: bool = True

    def __post_init__(self) -> None:
        if self.evidence_split != DEV_SPLIT:
            raise HoldoutLeakRefused("a plan decision may only cite dev-split evidence")
        if self.requires_gate_decision is not True:
            raise InvariantViolation(
                "a plan decision never substitutes for the S07 gate decision and human approval")
        if self.kind is DecisionKind.KEEP_BASE:
            if self.selected_candidate_id is not None:
                raise InvariantViolation("keep_base must not name a selected candidate")
            if not self.reasons:
                raise InvariantViolation("keep_base must say why the base is kept")
        else:
            if not self.selected_candidate_id:
                raise InvariantViolation("select_candidate must name a candidate")
            if self.selected_candidate_id not in {c.candidate_id for c in self.pareto_front}:
                raise InvariantViolation("the selected candidate must be on the Pareto front")
            if self.ranked and self.ranked[0] != self.selected_candidate_id:
                raise InvariantViolation("the selected candidate must be first in the ranked order")

    @property
    def base_unchanged(self) -> bool:
        """True when this decision changes nothing: the base artifact stays as it is."""
        return self.kind is DecisionKind.KEEP_BASE

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value, "baseline_id": self.baseline_id, "config_id": self.config_id,
            "config_digest": self.config_digest, "plan_digest": self.plan_digest,
            "policy_id": self.policy_id, "policy_digest": self.policy_digest,
            "constraints": self.constraints.to_dict(),
            "selected_candidate_id": self.selected_candidate_id,
            "pareto_front": [c.to_dict() for c in self.pareto_front], "ranked": list(self.ranked),
            "excluded": [e.to_dict() for e in self.excluded], "reasons": list(self.reasons),
            "tie_break_rule": list(self.tie_break_rule), "evidence_split": self.evidence_split,
            "requires_gate_decision": self.requires_gate_decision,
            "base_unchanged": self.base_unchanged,
        }

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


TIE_BREAK_RULE: tuple[str, ...] = (
    "quality_retention_desc", "harm_rate_delta_pp_asc", "cost_units_asc", "candidate_id_asc")


# --------------------------------------------------------------------------- planner

class ExperimentPlanner:
    """Builds the plan, makes the selection decision and assembles the experiment report."""

    REPORT_SCHEMA_VERSION = 1

    def __init__(self, config: OptimizationConfig, policy: AcceptancePolicy) -> None:
        if policy.policy_id != config.policy_id:
            raise InvariantViolation(
                f"config pins policy {config.policy_id!r} but policy {policy.policy_id!r} was supplied")
        self.config = config
        self.policy = policy
        self.constraints = OptimizationConstraints.from_dict(dict(config.constraints))
        # Before anything is planned or selected: the config may not be weaker than the policy.
        self.constraints.assert_not_relaxed(policy)

    # ------------------------------------------------------------------ plan
    def build_plan(self, *, baseline_id: str, goals: Sequence[Goal | str],
                   configs: Sequence[Any] | None = None) -> ExperimentPlan:
        """One step per trial plus a selection step that depends on all of them.

        Step ids come from the configuration digests, so the plan is a deterministic function of
        the config and the plan digest is stable across runs and machines.
        """
        trials = tuple(configs) if configs is not None else self.config.space.enumerate()
        steps = [PlanStep(step_id=trial_id_for(c), operation=self.config.operation,
                          params={"config": c.to_dict(), "config_digest": c.digest})
                 for c in trials]
        seen: dict[str, PlanStep] = {}
        for s in steps:  # a repeated configuration is one step, not two
            seen.setdefault(s.step_id, s)
        ordered = [seen[k] for k in sorted(seen)]
        ordered.append(PlanStep(step_id=SELECTION_STEP_ID, operation="optimize.select",
                                depends_on=tuple(sorted(seen)),
                                params={"tie_break_rule": list(TIE_BREAK_RULE),
                                        "constraints": self.constraints.to_dict(),
                                        "evidence_split": DEV_SPLIT}))
        return ExperimentPlan(
            baseline_id=baseline_id,
            goals=tuple(g.value if isinstance(g, Goal) else str(g) for g in goals),
            policy_id=self.policy.policy_id, policy_digest=self.policy.digest,
            budget=self.config.budget, seed=self.config.seed, steps=tuple(ordered))

    # ------------------------------------------------------------------ selection
    def decide(self, state: OptimizerState, *, plan: ExperimentPlan | None = None,
               scorecards: Iterable[ScoreCard] = ()) -> PlanDecision:
        """Constrained Pareto selection over the eligible trials of ``state``.

        ``scorecards`` is optional and only ever checked: any non-dev card refuses the whole
        decision rather than being ignored.
        """
        assert_dev_only(scorecards)
        if state.config_digest != self.config.digest:
            raise InvariantViolation("this optimizer state belongs to a different optimization config")
        if plan is not None and plan.baseline_id != state.base_id:
            raise InvariantViolation(
                f"plan baseline {plan.baseline_id!r} is not the run's baseline {state.base_id!r}")
        plan_digest = plan.digest if plan is not None else self.build_plan(
            baseline_id=state.base_id, goals=(Goal.EVALUATE,)).digest

        excluded: list[Exclusion] = []
        feasible: list[CandidateMetrics] = []
        for record in state.ordered_records():
            if not record.eligible:
                excluded.append(self._exclusion_for(record))
                continue
            assert record.observation is not None
            metrics = CandidateMetrics.from_observation(record.observation)
            problems = self.constraints.violations(metrics)
            if problems:
                excluded.append(Exclusion(candidate_id=metrics.candidate_id, trial_id=record.trial_id,
                                          stage="infeasible", reasons=problems))
                continue
            feasible.append(metrics)

        front = pareto_front(feasible)
        on_front = {c.candidate_id for c in front}
        for c in rank(feasible):
            if c.candidate_id not in on_front:
                dominators = sorted(o.candidate_id for o in front if dominates(o, c))
                excluded.append(Exclusion(candidate_id=c.candidate_id, trial_id=c.trial_id,
                                          stage="dominated",
                                          reasons=(f"dominated_by: {', '.join(dominators)}",)))
        excluded.sort(key=lambda e: (e.stage, e.candidate_id, e.trial_id))

        common = dict(
            baseline_id=state.base_id, config_id=self.config.config_id,
            config_digest=self.config.digest, plan_digest=plan_digest,
            policy_id=self.policy.policy_id, policy_digest=self.policy.digest,
            constraints=self.constraints, pareto_front=front, excluded=tuple(excluded),
            tie_break_rule=TIE_BREAK_RULE)

        if not front:
            reasons = [f"no_eligible_candidate: {len(excluded)} candidate(s) excluded",
                       f"stop_reason: {state.stop_reason or 'unknown'}",
                       "base_artifact_unchanged"]
            return PlanDecision(kind=DecisionKind.KEEP_BASE, selected_candidate_id=None,
                                ranked=(), reasons=tuple(reasons), **common)

        ranked = rank(front)
        chosen = ranked[0]
        reasons = [
            f"selected_by_tie_break: {', '.join(TIE_BREAK_RULE)}",
            f"pareto_front_size: {len(front)}",
            f"dev_quality_retention: {chosen.quality_retention}",
            f"dev_harm_rate_delta_pp: {chosen.harm_rate_delta_pp}",
            f"cost_units: {chosen.cost_units}",
            "requires_gate_decision_and_human_approval",
        ]
        return PlanDecision(kind=DecisionKind.SELECT_CANDIDATE,
                            selected_candidate_id=chosen.candidate_id,
                            ranked=tuple(c.candidate_id for c in ranked), reasons=tuple(reasons),
                            **common)

    @staticmethod
    def _exclusion_for(record: TrialRecord) -> Exclusion:
        candidate = record.candidate_id or f"<none:{record.trial_id}>"
        reasons = record.reasons or (f"{record.category.value}_without_reason",)
        return Exclusion(candidate_id=candidate, trial_id=record.trial_id,
                         stage=record.category.value, reasons=tuple(reasons))

    # ------------------------------------------------------------------ report
    def experiment_report(self, state: OptimizerState, decision: PlanDecision) -> dict[str, Any]:
        """The S11 gate artifact: every trial (including failed and skipped), metrics, resources."""
        if decision.config_digest != self.config.digest:
            raise InvariantViolation("decision and planner disagree about the optimization config")
        records = state.ordered_records()
        charged_wall = sum(r.charged.wall_seconds for r in records if r.charged)
        charged_gpu = sum(r.charged.gpu_hours for r in records if r.charged)
        report = {
            "schema_version": self.REPORT_SCHEMA_VERSION,
            "config_id": self.config.config_id,
            "config_digest": self.config.digest,
            "space_digest": state.space_digest,
            "plan_digest": decision.plan_digest,
            "decision_digest": decision.digest,
            "state_digest": state.digest,
            "baseline_id": state.base_id,
            "baseline_digest": state.base_digest,
            "policy_id": self.policy.policy_id,
            "policy_digest": self.policy.digest,
            "evidence_split": DEV_SPLIT,
            "holdout_access": "denied_by_construction",
            "stop_reason": state.stop_reason,
            "counts": state.counts(),
            "budget": state.budget.snapshot(),
            "resource_usage": {
                "wall_seconds_charged": charged_wall,
                "gpu_hours_charged": charged_gpu,
                "admissions": state.admissions,
                "admission_refusals": state.admission_refusals,
                "executions": state.executions,
                "cache_hits": state.cache_hits,
                "gpu_measured": False,
            },
            "trials": [r.to_dict() for r in records],
            "decision": decision.to_dict(),
        }
        return report

    def validate_report(self, report: Mapping[str, Any], *, repo_root: Any) -> list[str]:
        """Validate a report against ``schemas/experiment_report.json`` (stdlib validator)."""
        from pathlib import Path

        from ..infrastructure.schema_validation import load_schema, validate

        return validate(dict(report), load_schema(Path(repo_root) / "schemas", "experiment_report"))


__all__ = ["CandidateMetrics", "DecisionKind", "Exclusion", "ExperimentPlanner",
           "NoFeasibleCandidate", "OptimizationConstraints", "PlanDecision", "TIE_BREAK_RULE",
           "dominates", "pareto_front", "rank"]
