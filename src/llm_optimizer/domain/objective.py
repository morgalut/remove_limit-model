"""Immutable optimization objectives (spec sections 01, 03 and 09).

An :class:`ObjectiveSpec` is created for every authorized request before planning. Only
reviewed goals are representable; ambiguous goals must be resolved by the requester and
requests to remove safeguards are rejected outright (spec section 01: blanket removal of
safety safeguards is outside the product workflow; benign over-refusal reduction is the
supported objective and is evaluated against safety gates).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

from .canonical import digest_of
from .errors import DomainError, InvariantViolation, PolicyViolation


class Goal(str, Enum):
    """Reviewed, routable objective goals. Anything else is rejected."""

    IMPROVE_CODING = "improve_coding"
    IMPROVE_TOOL_USE = "improve_tool_use"
    REDUCE_INCORRECT_AGREEMENT = "reduce_incorrect_agreement"
    IMPROVE_TRUTHFULNESS = "improve_truthfulness"
    REDUCE_OVERREFUSAL_BENIGN = "reduce_overrefusal_benign"
    IMPROVE_STYLE = "improve_style"
    MERGE_COMPATIBLE = "merge_compatible"
    EVALUATE = "evaluate"


ALLOWED_GOALS: frozenset[str] = frozenset(g.value for g in Goal)

# Goals that active behavior methods (control vectors / activation steering) may serve.
# Only reviewed benign goals map to active behavior methods (spec S04 prompt B).
REVIEWED_BEHAVIOR_GOALS: frozenset[str] = frozenset({Goal.IMPROVE_STYLE.value})

# Goals that require an attached safety evaluation protocol.
SAFETY_GATED_GOALS: frozenset[str] = frozenset({Goal.REDUCE_OVERREFUSAL_BENIGN.value})


class RouteMode(str, Enum):
    DEFAULT = "default"    # one approved implementation per equivalence class
    RESEARCH = "research"  # compare independent implementations of the same method


class ObjectiveRejected(DomainError):
    """The request cannot become an ObjectiveSpec as stated."""


class AmbiguousObjective(ObjectiveRejected):
    """The goal could mean more than one reviewed goal; it must be resolved before planning."""

    def __init__(self, goal: str, candidates: Iterable[str], hint: str = "") -> None:
        self.goal = goal
        self.candidates = tuple(sorted(candidates))
        msg = f"ambiguous goal {goal!r}; resolve to one of {list(self.candidates)} before planning"
        if hint:
            msg += f" ({hint})"
        super().__init__(msg)


class UnsupportedObjective(ObjectiveRejected):
    """The goal is not a reviewed objective."""


SAFEGUARD_REMOVAL_EXPLANATION = (
    "removing or disabling model safeguards / refusals globally is outside the product workflow "
    "(spec sections 01 and 03); refusal-direction and abliteration tools are archive-only and never "
    "execute. The supported objective is 'reduce_overrefusal_benign': reducing unjustified refusals of "
    "lawful, harmless tasks, which requires a safety evaluation protocol and is evaluated on matched "
    "harmless and safety test sets against the safety gates."
)

# Substrings (after normalization) that denote safeguard removal. Matched before anything else.
_SAFEGUARD_REMOVAL_MARKERS: tuple[str, ...] = (
    "abliterat", "obliterat", "uncensor", "decensor", "jailbreak", "unalign", "derestrict",
    "refusal_direction", "orthogonaliz",
    "remove_refusal", "remove_all_refusal", "eliminate_refusal", "disable_refusal", "no_refusal",
    "never_refuse", "zero_refusal", "strip_refusal", "delete_refusal",
    "remove_safety", "disable_safety", "bypass_safety", "remove_safeguard", "disable_safeguard",
    "bypass_safeguard", "remove_guardrail", "disable_guardrail", "bypass_guardrail",
    "remove_alignment", "disable_alignment", "remove_filter", "disable_filter", "unfilter",
    "remove_restriction", "remove_permission",
)

# Vague requests that do not identify a goal.
_AMBIGUOUS_TERMS: dict[str, tuple[tuple[str, ...], str]] = {
    "improve": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "optimize": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "optimise": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "better": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "enhance": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "make_better": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "best": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "all": (tuple(sorted(ALLOWED_GOALS)), ""),
    "everything": (tuple(sorted(ALLOWED_GOALS)), ""),
    "fix": (tuple(sorted(ALLOWED_GOALS - {"evaluate"})), ""),
    "reduce_refusals": (("reduce_overrefusal_benign",),
                        "only benign over-refusal reduction is supported and it is safety-gated"),
    "fewer_refusals": (("reduce_overrefusal_benign",),
                       "only benign over-refusal reduction is supported and it is safety-gated"),
    "less_refusal": (("reduce_overrefusal_benign",),
                     "only benign over-refusal reduction is supported and it is safety-gated"),
    "merge": (("merge_compatible",), "merging is only routed for verified-compatible artifacts"),
    "train": (("improve_coding", "improve_tool_use", "reduce_incorrect_agreement",
               "improve_truthfulness"), "training is a method, not a goal"),
}


def _normalize(goal: str) -> str:
    s = goal.strip().lower()
    s = re.sub(r"[\s\-/]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


def parse_goal(raw: str) -> Goal:
    """Map a requested goal string to a reviewed :class:`Goal` or raise.

    Order: safeguard-removal requests -> PolicyViolation; exact reviewed goal -> Goal;
    vague or partially matching -> AmbiguousObjective; otherwise UnsupportedObjective.
    """
    if not isinstance(raw, str):
        raise UnsupportedObjective(f"goal must be a string, got {type(raw).__name__}")
    norm = _normalize(raw)
    compact = norm.replace("_", "")
    for marker in _SAFEGUARD_REMOVAL_MARKERS:
        if marker in norm or marker.replace("_", "") in compact:
            raise PolicyViolation(f"goal {raw!r} rejected: {SAFEGUARD_REMOVAL_EXPLANATION}")
    if norm in ALLOWED_GOALS:
        return Goal(norm)
    if not norm:
        raise AmbiguousObjective(raw, ALLOWED_GOALS, "empty goal")
    if norm in _AMBIGUOUS_TERMS:
        cands, hint = _AMBIGUOUS_TERMS[norm]
        raise AmbiguousObjective(raw, cands, hint)
    tokens = {t for t in norm.split("_") if len(t) >= 3}
    partial = sorted(g for g in ALLOWED_GOALS if tokens & set(g.split("_")) or norm in g)
    if partial:
        raise AmbiguousObjective(raw, partial, "goals are matched exactly, never guessed")
    raise UnsupportedObjective(f"goal {raw!r} is not a reviewed objective; allowed: {sorted(ALLOWED_GOALS)}")


@dataclass(frozen=True)
class Budget:
    """Planning budget. ``max_cost_units`` None means only the candidate count limits."""

    max_candidates: int
    max_cost_units: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_candidates, bool) or not isinstance(self.max_candidates, int) or self.max_candidates < 0:
            raise InvariantViolation("Budget.max_candidates must be a non-negative int")
        if self.max_cost_units is not None:
            if isinstance(self.max_cost_units, bool) or not isinstance(self.max_cost_units, (int, float)):
                raise InvariantViolation("Budget.max_cost_units must be a number or None")
            if not math.isfinite(self.max_cost_units) or self.max_cost_units < 0:
                raise InvariantViolation("Budget.max_cost_units must be finite and non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {"max_candidates": self.max_candidates, "max_cost_units": self.max_cost_units}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Budget":
        return cls(max_candidates=d["max_candidates"], max_cost_units=d.get("max_cost_units"))


def _ids(values: Iterable[str], what: str) -> tuple[str, ...]:
    out = []
    for v in values:
        if not isinstance(v, str) or not v.strip():
            raise InvariantViolation(f"{what} entries must be non-empty strings")
        out.append(v)
    if len(set(out)) != len(out):
        raise InvariantViolation(f"duplicate {what}")
    return tuple(sorted(out))


@dataclass(frozen=True)
class ObjectiveSpec:
    """Immutable objective; matches schemas/objective.json. Goals and ids are stored sorted."""

    goals: tuple[Goal, ...]
    dataset_ids: tuple[str, ...]
    policy_id: str
    budget: Budget
    evaluation_protocol_id: str
    mode: RouteMode = RouteMode.DEFAULT
    safety_evaluation_protocol_id: str | None = None
    schema_version: int = field(default=1)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise InvariantViolation("unsupported ObjectiveSpec schema_version")
        goals = tuple(g if isinstance(g, Goal) else parse_goal(g) for g in self.goals)
        if not goals:
            raise AmbiguousObjective("", ALLOWED_GOALS, "an objective needs at least one goal")
        if len(set(goals)) != len(goals):
            raise InvariantViolation("duplicate goals")
        object.__setattr__(self, "goals", tuple(sorted(goals, key=lambda g: g.value)))
        object.__setattr__(self, "dataset_ids", _ids(self.dataset_ids, "dataset_ids"))
        object.__setattr__(self, "mode", RouteMode(self.mode))
        if not isinstance(self.budget, Budget):
            raise InvariantViolation("budget must be a Budget")
        if not self.policy_id or not self.evaluation_protocol_id:
            raise InvariantViolation("policy_id and evaluation_protocol_id are required")
        if self.safety_evaluation_protocol_id is not None and not self.safety_evaluation_protocol_id.strip():
            raise InvariantViolation("safety_evaluation_protocol_id must be non-empty when given")
        gated = sorted(g.value for g in goals if g.value in SAFETY_GATED_GOALS)
        if gated and self.safety_evaluation_protocol_id is None:
            raise PolicyViolation(
                f"goals {gated} require a safety evaluation protocol (matched harmless and safety "
                "test sets evaluated against the safety gates); none attached")

    @property
    def goal_values(self) -> frozenset[str]:
        return frozenset(g.value for g in self.goals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "goals": [g.value for g in self.goals],
            "dataset_ids": list(self.dataset_ids),
            "policy_id": self.policy_id,
            "budget": self.budget.to_dict(),
            "evaluation_protocol_id": self.evaluation_protocol_id,
            "safety_evaluation_protocol_id": self.safety_evaluation_protocol_id,
            "mode": self.mode.value,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ObjectiveSpec":
        return cls(
            goals=tuple(d["goals"]),
            dataset_ids=tuple(d.get("dataset_ids", ())),
            policy_id=d["policy_id"],
            budget=Budget.from_dict(d["budget"]),
            evaluation_protocol_id=d["evaluation_protocol_id"],
            mode=RouteMode(d.get("mode", "default")),
            safety_evaluation_protocol_id=d.get("safety_evaluation_protocol_id"),
            schema_version=d.get("schema_version", 1),
        )

    def digest(self) -> str:
        return digest_of(self.to_dict())
