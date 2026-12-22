"""Intent router (spec section 09): ObjectiveSpec + capability registry -> RouteTrace.

Routing is a pure, deterministic function of its inputs. Every registered capability appears
in the trace exactly once with an outcome (runnable | skipped | blocked | rejected) and a
primary reason, so every eligible, blocked or skipped method is explained.

Default mode keeps one implementation per equivalence class (tie-break: evidence VERIFIED
first, then ``capability_id``); research mode keeps every implementation of the same method so
they can be compared. Shared operations (``shared_operation_ids``) of the selected candidates
are listed once each, with their consumers, so upstream work is reused rather than repeated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..domain.artifacts import Track
from ..domain.canonical import digest_of
from ..domain.capability import (
    Capability,
    CapabilityRegistry,
    EvidenceStatus,
    ExecutionStatus,
    ProviderCatalog,
    provider_is_license_approved,
)
from ..domain.errors import InvariantViolation
from ..domain.objective import REVIEWED_BEHAVIOR_GOALS, Budget, ObjectiveSpec, RouteMode
from ..infrastructure.schema_validation import load_schema, validate
from ..ports.capability import CapabilityRegistryPort

DEFAULT_UNIT_COST = 1.0


class Outcome(str, Enum):
    RUNNABLE = "runnable"
    SKIPPED = "skipped"
    BLOCKED = "blocked"
    REJECTED = "rejected"


class Reason(str, Enum):
    SELECTED = "selected"
    NOT_MATCHING_OBJECTIVE = "not_matching_objective"
    ARCHIVE_ONLY = "archive_only"
    EVIDENCE_REJECTED = "evidence_rejected"
    UNREVIEWED_BEHAVIOR_OBJECTIVE = "unreviewed_behavior_objective"
    LICENSE_BLOCKED = "license_blocked"
    EXECUTION_DISABLED = "execution_disabled"
    UNSUPPORTED_MODEL = "unsupported_model"
    UNAVAILABLE_PROFILE = "unavailable_profile"
    UNKNOWN_RESOURCE_ESTIMATE = "unknown_resource_estimate"
    DUPLICATE_SEMANTICS = "duplicate_semantics"
    INSUFFICIENT_BUDGET = "insufficient_budget"


# Static checks in precedence order: the first failing one is the primary reason.
_STATIC_ORDER: tuple[tuple[Reason, Outcome], ...] = (
    (Reason.NOT_MATCHING_OBJECTIVE, Outcome.SKIPPED),
    (Reason.ARCHIVE_ONLY, Outcome.REJECTED),
    (Reason.EVIDENCE_REJECTED, Outcome.REJECTED),
    (Reason.UNREVIEWED_BEHAVIOR_OBJECTIVE, Outcome.REJECTED),
    (Reason.LICENSE_BLOCKED, Outcome.BLOCKED),
    (Reason.EXECUTION_DISABLED, Outcome.BLOCKED),
    (Reason.UNSUPPORTED_MODEL, Outcome.BLOCKED),
    (Reason.UNAVAILABLE_PROFILE, Outcome.BLOCKED),
    (Reason.UNKNOWN_RESOURCE_ESTIMATE, Outcome.BLOCKED),
)


@dataclass(frozen=True)
class RouteEntry:
    capability_id: str
    implementation_id: str
    algorithm_family: str
    equivalence_class: str
    outcome: Outcome
    reason: Reason
    details: tuple[str, ...]
    matched_goals: tuple[str, ...]
    duplicate_of: str | None = None
    estimated_cost: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "implementation_id": self.implementation_id,
            "algorithm_family": self.algorithm_family,
            "equivalence_class": self.equivalence_class,
            "outcome": self.outcome.value,
            "reason": self.reason.value,
            "details": list(self.details),
            "matched_goals": list(self.matched_goals),
            "duplicate_of": self.duplicate_of,
            "estimated_cost": self.estimated_cost,
        }


@dataclass(frozen=True)
class SharedOperation:
    operation_id: str
    consumers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"operation_id": self.operation_id, "consumers": list(self.consumers), "executions": 1}


@dataclass(frozen=True)
class RouteTrace:
    """Immutable routing evidence; matches schemas/route_trace.json."""

    objective_digest: str
    registry_digest: str
    mode: RouteMode
    budget: Budget
    available_profiles: tuple[str, ...]
    model_traits: tuple[str, ...]
    entries: tuple[RouteEntry, ...]
    shared_operations: tuple[SharedOperation, ...]
    schema_version: int = 1

    def runnable(self) -> tuple[RouteEntry, ...]:
        return tuple(e for e in self.entries if e.outcome is Outcome.RUNNABLE)

    def entry(self, capability_id: str) -> RouteEntry:
        for e in self.entries:
            if e.capability_id == capability_id:
                return e
        raise KeyError(capability_id)

    def summary(self) -> dict[str, int]:
        out = {o.value: 0 for o in Outcome}
        for e in self.entries:
            out[e.outcome.value] += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "objective_digest": self.objective_digest,
            "registry_digest": self.registry_digest,
            "mode": self.mode.value,
            "budget": self.budget.to_dict(),
            "available_profiles": list(self.available_profiles),
            "model_traits": list(self.model_traits),
            "entries": [e.to_dict() for e in self.entries],
            "shared_operations": [s.to_dict() for s in self.shared_operations],
            "summary": self.summary(),
        }

    def digest(self) -> str:
        return digest_of(self.to_dict())


def _static_failures(
    cap: Capability,
    goals: frozenset[str],
    registry: CapabilityRegistryPort,
    profiles: frozenset[str],
    traits: frozenset[str],
    cost_estimates: Mapping[str, float] | None,
) -> dict[Reason, str]:
    fails: dict[Reason, str] = {}
    matched = goals & set(cap.allowed_objectives)
    if not matched:
        fails[Reason.NOT_MATCHING_OBJECTIVE] = (
            f"serves {list(cap.allowed_objectives)}, objective asks {sorted(goals)}")
    entries = registry.provider_entries(cap)
    archived = sorted(e.repo_id for e in entries if e.track is Track.ARCHIVE_ONLY)
    if archived or cap.execution_status is ExecutionStatus.ARCHIVE_ONLY_NEVER_EXECUTABLE:
        fails[Reason.ARCHIVE_ONLY] = f"archive-only, never executable (providers {archived or list(cap.provider_repo_ids)})"
    if cap.evidence_status is EvidenceStatus.REJECTED:
        fails[Reason.EVIDENCE_REJECTED] = "evidence_status REJECTED"
    if cap.is_behavior_method and matched - REVIEWED_BEHAVIOR_GOALS:
        fails[Reason.UNREVIEWED_BEHAVIOR_OBJECTIVE] = (
            f"behavior method requested for unreviewed goals {sorted(matched - REVIEWED_BEHAVIOR_GOALS)}")
    unlicensed = [e for e in entries if not provider_is_license_approved(e)]
    if unlicensed:
        fails[Reason.LICENSE_BLOCKED] = "; ".join(
            f"{e.repo_id}: license_decision={e.license_decision}, executable={str(e.executable).lower()}"
            for e in unlicensed)
    if cap.execution_status is not ExecutionStatus.ENABLED or cap.evidence_status is not EvidenceStatus.VERIFIED:
        fails[Reason.EXECUTION_DISABLED] = (
            f"execution_status={cap.execution_status.value}, evidence_status={cap.evidence_status.value}")
    missing = sorted(set(cap.supported_model_constraints) - traits)
    if missing:
        fails[Reason.UNSUPPORTED_MODEL] = f"model lacks verified traits {missing}"
    if cap.runtime_profile_id not in profiles:
        fails[Reason.UNAVAILABLE_PROFILE] = f"runtime profile {cap.runtime_profile_id!r} not available"
    if cost_estimates is not None and cap.resource_estimator_id not in cost_estimates:
        fails[Reason.UNKNOWN_RESOURCE_ESTIMATE] = f"no estimate from {cap.resource_estimator_id!r}"
    return fails


def _cost(cap: Capability, cost_estimates: Mapping[str, float] | None) -> float:
    if cost_estimates is None:
        return DEFAULT_UNIT_COST
    return float(cost_estimates[cap.resource_estimator_id])


def _base(cap: Capability, matched: Iterable[str], outcome: Outcome, reason: Reason,
          details: Iterable[str], duplicate_of: str | None = None, cost: float | None = None) -> RouteEntry:
    return RouteEntry(
        capability_id=cap.capability_id, implementation_id=cap.implementation_id,
        algorithm_family=cap.algorithm_family, equivalence_class=cap.equivalence_class,
        outcome=outcome, reason=reason, details=tuple(details), matched_goals=tuple(sorted(matched)),
        duplicate_of=duplicate_of, estimated_cost=cost)


def route(
    objective: ObjectiveSpec,
    registry: CapabilityRegistryPort,
    budget: Budget | None = None,
    available_profiles: Iterable[str] = (),
    *,
    model_traits: Iterable[str] = (),
    cost_estimates: Mapping[str, float] | None = None,
) -> RouteTrace:
    """Route ``objective`` over ``registry``; deterministic for identical inputs.

    ``budget`` overrides ``objective.budget`` when given. ``model_traits`` are verified facts
    about the base model (e.g. ``verified_base_lineage``); a capability whose
    ``supported_model_constraints`` are not all present is ``unsupported_model`` (no claim of
    untested model support). ``cost_estimates`` maps ``resource_estimator_id`` to cost units;
    when omitted every candidate costs 1 unit.
    """
    eff_budget = budget if budget is not None else objective.budget
    profiles = frozenset(available_profiles)
    traits = frozenset(model_traits)
    if cost_estimates is not None:
        for k, v in cost_estimates.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise InvariantViolation(f"cost estimate for {k!r} must be a non-negative number")
    goals = objective.goal_values
    caps = sorted(registry.capabilities(), key=lambda c: c.capability_id)

    decided: dict[str, RouteEntry] = {}
    eligible: list[Capability] = []
    for cap in caps:
        matched = goals & set(cap.allowed_objectives)
        fails = _static_failures(cap, goals, registry, profiles, traits, cost_estimates)
        if fails:
            primary, outcome = next((r, o) for r, o in _STATIC_ORDER if r in fails)
            details = [f"{r.value}: {fails[r]}" for r, _ in _STATIC_ORDER if r in fails]
            decided[cap.capability_id] = _base(cap, matched, outcome, primary, details)
        else:
            eligible.append(cap)

    # Duplicate-equivalence grouping.
    selected: list[Capability] = []
    if objective.mode is RouteMode.RESEARCH:
        selected = list(eligible)
    else:
        groups: dict[str, list[Capability]] = {}
        for cap in eligible:
            groups.setdefault(cap.equivalence_class, []).append(cap)
        for klass in sorted(groups):
            ranked = sorted(groups[klass], key=lambda c: (c.evidence_status is not EvidenceStatus.VERIFIED,
                                                          c.capability_id))
            rep = ranked[0]
            selected.append(rep)
            for dup in ranked[1:]:
                decided[dup.capability_id] = _base(
                    dup, goals & set(dup.allowed_objectives), Outcome.SKIPPED, Reason.DUPLICATE_SEMANTICS,
                    [f"duplicate_semantics: equivalence class {klass!r} already represented by "
                     f"{rep.capability_id} ({rep.implementation_id}); use research mode to compare"],
                    duplicate_of=rep.capability_id)

    # Budget allocation in stable capability_id order.
    spent = 0.0
    count = 0
    for cap in sorted(selected, key=lambda c: c.capability_id):
        matched = goals & set(cap.allowed_objectives)
        cost = _cost(cap, cost_estimates)
        if count >= eff_budget.max_candidates:
            decided[cap.capability_id] = _base(
                cap, matched, Outcome.BLOCKED, Reason.INSUFFICIENT_BUDGET,
                [f"insufficient_budget: candidate limit {eff_budget.max_candidates} reached"], cost=cost)
            continue
        if eff_budget.max_cost_units is not None and spent + cost > eff_budget.max_cost_units:
            decided[cap.capability_id] = _base(
                cap, matched, Outcome.BLOCKED, Reason.INSUFFICIENT_BUDGET,
                [f"insufficient_budget: cost {cost:g} exceeds remaining {eff_budget.max_cost_units - spent:g} units"],
                cost=cost)
            continue
        spent += cost
        count += 1
        decided[cap.capability_id] = _base(
            cap, matched, Outcome.RUNNABLE, Reason.SELECTED,
            [f"selected: eligible representative of equivalence class {cap.equivalence_class!r}"], cost=cost)

    entries = tuple(decided[c.capability_id] for c in caps)
    ops: dict[str, list[str]] = {}
    for e in entries:
        if e.outcome is Outcome.RUNNABLE:
            for op in registry.get(e.capability_id).shared_operation_ids:
                ops.setdefault(op, []).append(e.capability_id)
    shared = tuple(SharedOperation(op, tuple(sorted(ops[op]))) for op in sorted(ops))

    return RouteTrace(
        objective_digest=objective.digest(),
        registry_digest=registry.digest(),
        mode=objective.mode,
        budget=eff_budget,
        available_profiles=tuple(sorted(profiles)),
        model_traits=tuple(sorted(traits)),
        entries=entries,
        shared_operations=shared,
    )


# --- loading capability contracts from disk -------------------------------------------------

CAPABILITIES_DIR = Path("configs/capabilities")
CATALOG_PATH = Path("manifests/repositories/catalog.json")
SCHEMAS_DIR = Path("schemas")


class JsonCapabilitySource:
    """Reads one capability contract per ``<capability_id>.json`` file, schema-validated."""

    def __init__(self, directory: Path, schema: Mapping[str, Any]) -> None:
        self._dir = Path(directory)
        self._schema = dict(schema)

    def load(self) -> list[Capability]:
        caps: list[Capability] = []
        for p in sorted(self._dir.glob("*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise InvariantViolation(f"{p.name}: invalid JSON: {exc}") from exc
            errors = validate(doc, self._schema)
            if errors:
                raise InvariantViolation(f"{p.name}: schema errors: {errors}")
            if p.stem != doc["capability_id"]:
                raise InvariantViolation(f"{p.name}: file name must equal capability_id {doc['capability_id']!r}")
            caps.append(Capability.from_dict(doc))
        return caps


def load_provider_catalog(root: Path) -> ProviderCatalog:
    doc = json.loads((Path(root) / CATALOG_PATH).read_text(encoding="utf-8"))
    return ProviderCatalog.from_catalog_document(doc)


def load_registry(root: Path, capabilities_dir: Path | None = None) -> CapabilityRegistry:
    """Load catalog + capability contracts under ``root`` into a policy-checked registry."""
    root = Path(root)
    schema = load_schema(root / SCHEMAS_DIR, "capability")
    registry = CapabilityRegistry(load_provider_catalog(root))
    source = JsonCapabilitySource(capabilities_dir or root / CAPABILITIES_DIR, schema)
    registry.register_all(source.load())
    return registry
