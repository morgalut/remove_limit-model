"""Deterministic bounded search with exact budget accounting (spec section 09, stage S11).

The optimizer explores a *finite, ordered* search space, executes trials through injected ports
(executor, S05 cache, S06 scheduler) and screens them on the **dev split only**. It never selects:
selection is `application/planner.py`, and promotion still needs an S07 gate decision plus a human
approval.

Four properties are encoded in the types rather than left to the caller:

* **The holdout is unreachable.** :class:`TrialObservation` refuses any split but ``dev``, so a
  holdout measurement cannot be *constructed*, let alone used; and
  :class:`DeterministicOptimizer` is hard-wired to ``CacheScope.OPTIMIZER``, so reading an
  evaluator-private cache entry raises ``CacheScopeViolation`` in the S05 ledger (ADR: spec
  section 10 reuse rules). There is no constructor argument that turns either barrier off.
* **The budget cannot be overspent.** :class:`BudgetLedger` reserves a trial's full ceiling
  *before* it runs and refuses the trial that would exceed a cap (it does not stop after
  overspending). Spend plus outstanding reservations is asserted against the caps after every
  mutation, so an overspend is an ``InvariantViolation``, not a reported number.
* **Search is reproducible.** Parameters are stored sorted by name and enumerated in a fixed
  odometer order, so registration order cannot change the plan. Every decision carries a digest.
* **Work is never silently repeated.** A repeated configuration is deduplicated by its digest and,
  across runs, reused from the S05 cache under its eleven-field semantic key.

Optuna is deliberately *not* used: core is stdlib-only (AGENTS.md rule 1, ADR-001/ADR-008). The
spec allows "Optuna **or** deterministic bounded search"; this is the latter. An Optuna study can
only ever be an out-of-process adapter under ``worker-packages/`` that proposes configurations
through :class:`TrialExecutorPort`-shaped requests; nothing in this module imports it.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence, runtime_checkable

from ..domain.canonical import digest_of, is_digest
from ..domain.errors import InvariantViolation, PolicyViolation, ReasonCode, is_retryable
from ..domain.experiments import (
    Attempt,
    AttemptState,
    IllegalTransition,
    RunBudget,
    Trial,
    TrialState,
)
from ..domain.job import CacheClass, CacheScope, freeze_json, semantic_key, thaw_json
from ..domain.resources import EstimateSource, ResourceRequest, WorkloadClass
from ..domain.scorecard import ScoreCard

DEV_SPLIT = "dev"
MILLI = 1000
CONFIG_SCHEMA_RELPATH = Path("configs/optimization/config.schema.json")

# Quantization for objective comparisons. Floats are compared as integers in units of 1e-9 so that
# representation noise can never reorder two otherwise equal candidates.
QUANTUM = 10 ** 9


class OptimizerRefused(PolicyViolation):
    """A trial or a configuration was refused before anything was executed."""


class BudgetExceeded(OptimizerRefused):
    """The next trial would exceed a cap; it is refused rather than run."""

    def __init__(self, trial_id: str, reasons: Sequence[str]) -> None:
        self.trial_id = trial_id
        self.reasons = tuple(reasons)
        super().__init__(f"trial {trial_id} refused: " + "; ".join(self.reasons))


class BudgetOverrun(InvariantViolation):
    """An executor consumed more than the ceiling it was given. The ceiling is still charged."""


class HoldoutLeakRefused(PolicyViolation):
    """Something other than a dev-split measurement reached the optimizer."""


class SearchSpaceTooLarge(InvariantViolation):
    """The declared space exceeds its own bound; an unbounded search is not representable."""


# --------------------------------------------------------------------------- search space

def quantize(value: float) -> int:
    """Compare floats as integers in units of 1e-9 so representation noise cannot reorder them."""
    return int(round(value * QUANTUM))


def _finite(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InvariantViolation(f"{what} must be a finite number, got {value!r}")
    return float(value)


def _milli_ceil(value: float, what: str) -> int:
    """Convert to integer milli-units, **rounding up**, so rounding never creates budget."""
    v = _finite(value, what)
    if v < 0:
        raise InvariantViolation(f"{what} must be non-negative, got {value!r}")
    return math.ceil(round(v * MILLI, 9))


@dataclass(frozen=True)
class ParameterSpec:
    """One axis of the search space: a finite, ordered, duplicate-free list of values."""

    name: str
    values: tuple[Any, ...]

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise InvariantViolation("parameter name is required")
        values = tuple(freeze_json(v) for v in self.values)
        if not values:
            raise InvariantViolation(f"parameter {self.name!r} has no values")
        seen = [digest_of(thaw_json(v)) for v in values]
        if len(set(seen)) != len(seen):
            raise InvariantViolation(f"parameter {self.name!r} has duplicate values")
        object.__setattr__(self, "values", values)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "values": [thaw_json(v) for v in self.values]}


@dataclass(frozen=True)
class TrialConfig:
    """One point of the search space. Its digest is its identity."""

    values: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", freeze_json(dict(self.values)))

    def to_dict(self) -> dict[str, Any]:
        return thaw_json(self.values)

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


@dataclass(frozen=True)
class SearchSpace:
    """A bounded grid. Parameters are stored sorted by name, so registration order cannot matter."""

    parameters: tuple[ParameterSpec, ...]
    max_configurations: int

    def __post_init__(self) -> None:
        params = tuple(sorted(self.parameters, key=lambda p: p.name))
        names = [p.name for p in params]
        if not params:
            raise InvariantViolation("a search space needs at least one parameter")
        if len(set(names)) != len(names):
            raise InvariantViolation("duplicate parameter name")
        if isinstance(self.max_configurations, bool) or not isinstance(self.max_configurations, int) \
                or self.max_configurations < 1:
            raise InvariantViolation("max_configurations must be a positive integer")
        object.__setattr__(self, "parameters", params)
        if self.cardinality > self.max_configurations:
            raise SearchSpaceTooLarge(
                f"search space has {self.cardinality} configurations, bound is {self.max_configurations}")

    @property
    def cardinality(self) -> int:
        n = 1
        for p in self.parameters:
            n *= len(p.values)
        return n

    def enumerate(self) -> tuple[TrialConfig, ...]:
        """Odometer order: the last parameter (by sorted name) varies fastest. Deterministic."""
        combos = itertools.product(*[p.values for p in self.parameters])
        return tuple(TrialConfig(dict(zip([p.name for p in self.parameters], combo))) for combo in combos)

    def to_dict(self) -> dict[str, Any]:
        return {"max_configurations": self.max_configurations,
                "parameters": [p.to_dict() for p in self.parameters]}

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


# --------------------------------------------------------------------------- budget accounting

@dataclass(frozen=True)
class TrialCost:
    """What a trial may consume (as a reservation) or did consume (as a settlement)."""

    wall_seconds: float = 0.0
    gpu_hours: float = 0.0

    def __post_init__(self) -> None:
        _milli_ceil(self.wall_seconds, "wall_seconds")
        _milli_ceil(self.gpu_hours, "gpu_hours")

    @property
    def wall_millis(self) -> int:
        return _milli_ceil(self.wall_seconds, "wall_seconds")

    @property
    def gpu_millis(self) -> int:
        return _milli_ceil(self.gpu_hours, "gpu_hours")

    def to_dict(self) -> dict[str, Any]:
        return {"wall_seconds": self.wall_seconds, "gpu_hours": self.gpu_hours}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TrialCost":
        return cls(wall_seconds=float(d.get("wall_seconds", 0.0)), gpu_hours=float(d.get("gpu_hours", 0.0)))


class BudgetLedger:
    """Exact, integer budget accounting against a :class:`RunBudget`.

    A trial is *reserved* before it runs and *settled* with its actual cost afterwards. Spend plus
    outstanding reservations never exceeds a cap: ``reserve`` refuses first, and the invariant is
    re-asserted after every mutation. Costs are integer milli-units rounded up at the boundary.
    """

    def __init__(self, budget: RunBudget, *, trials_committed: int = 0, wall_millis: int = 0,
                 gpu_millis: int = 0, reservations: Mapping[str, TrialCost] | None = None) -> None:
        if not isinstance(budget, RunBudget):
            raise InvariantViolation("BudgetLedger needs a RunBudget")
        self.budget = budget
        self.trials_committed = int(trials_committed)
        self.wall_millis = int(wall_millis)
        self.gpu_millis = int(gpu_millis)
        self.reservations: dict[str, TrialCost] = dict(reservations or {})
        self._assert_within_caps()

    # ------------------------------------------------------------------ caps
    @property
    def cap_wall_millis(self) -> int:
        return self.budget.max_wall_seconds * MILLI

    @property
    def cap_gpu_millis(self) -> int:
        return _milli_ceil(self.budget.max_gpu_hours, "max_gpu_hours")

    def _outstanding(self) -> tuple[int, int, int]:
        wall = sum(c.wall_millis for c in self.reservations.values())
        gpu = sum(c.gpu_millis for c in self.reservations.values())
        return len(self.reservations), wall, gpu

    def _assert_within_caps(self) -> None:
        n, wall, gpu = self._outstanding()
        problems = []
        if self.trials_committed + n > self.budget.max_trials:
            problems.append(f"trials {self.trials_committed}+{n} > {self.budget.max_trials}")
        if self.wall_millis + wall > self.cap_wall_millis:
            problems.append(f"wall {self.wall_millis}+{wall} > {self.cap_wall_millis} (millis)")
        if self.gpu_millis + gpu > self.cap_gpu_millis:
            problems.append(f"gpu {self.gpu_millis}+{gpu} > {self.cap_gpu_millis} (milli-hours)")
        if problems:
            raise InvariantViolation("budget overspent: " + "; ".join(problems))

    # ------------------------------------------------------------------ operations
    def check(self, cost: TrialCost) -> tuple[str, ...]:
        """Every cap ``cost`` would exceed right now (empty means affordable). Never mutates."""
        n, wall, gpu = self._outstanding()
        reasons: list[str] = []
        if self.trials_committed + n + 1 > self.budget.max_trials:
            reasons.append(
                f"max_trials: {self.trials_committed} committed + {n} reserved + 1 > "
                f"{self.budget.max_trials}")
        if self.wall_millis + wall + cost.wall_millis > self.cap_wall_millis:
            reasons.append(
                f"max_wall_seconds: {(self.wall_millis + wall + cost.wall_millis) / MILLI} > "
                f"{self.budget.max_wall_seconds}")
        if self.gpu_millis + gpu + cost.gpu_millis > self.cap_gpu_millis:
            reasons.append(
                f"max_gpu_hours: {(self.gpu_millis + gpu + cost.gpu_millis) / MILLI} > "
                f"{self.budget.max_gpu_hours}")
        return tuple(reasons)

    def reserve(self, trial_id: str, cost: TrialCost) -> None:
        """Hold ``cost`` for ``trial_id`` or refuse. Atomic: a refusal leaves the ledger unchanged."""
        if trial_id in self.reservations:
            raise InvariantViolation(f"trial {trial_id} already holds a reservation")
        reasons = self.check(cost)
        if reasons:
            raise BudgetExceeded(trial_id, reasons)
        self.reservations[trial_id] = cost
        self._assert_within_caps()

    def settle(self, trial_id: str, actual: TrialCost) -> TrialCost:
        """Charge what the trial actually used and free the rest. Returns the amount charged.

        An executor that used more than its ceiling has broken the port contract: the ceiling is
        charged (so the cap still holds) and :class:`BudgetOverrun` is raised for the caller to
        record. Nothing beyond the reservation is ever charged.
        """
        try:
            reserved = self.reservations.pop(trial_id)
        except KeyError:
            raise InvariantViolation(f"trial {trial_id} has no reservation to settle") from None
        overrun = actual.wall_millis > reserved.wall_millis or actual.gpu_millis > reserved.gpu_millis
        charged = reserved if overrun else actual
        self.wall_millis += charged.wall_millis
        self.gpu_millis += charged.gpu_millis
        self.trials_committed += 1
        self._assert_within_caps()
        if overrun:
            raise BudgetOverrun(
                f"trial {trial_id} used {actual.to_dict()} against a ceiling of {reserved.to_dict()}; "
                f"the ceiling was charged")
        return charged

    def release(self, trial_id: str) -> None:
        """Drop a reservation for a trial that never ran. No charge, no committed trial."""
        self.reservations.pop(trial_id, None)

    def snapshot(self) -> dict[str, Any]:
        n, wall, gpu = self._outstanding()
        return {
            "caps": self.budget.to_dict(),
            "trials_committed": self.trials_committed,
            "trials_reserved": n,
            "wall_seconds_spent": self.wall_millis / MILLI,
            "gpu_hours_spent": self.gpu_millis / MILLI,
            "wall_seconds_remaining": (self.cap_wall_millis - self.wall_millis - wall) / MILLI,
            "gpu_hours_remaining": (self.cap_gpu_millis - self.gpu_millis - gpu) / MILLI,
            "trials_remaining": self.budget.max_trials - self.trials_committed - n,
            # Computed, not asserted. It can only ever be true, because _assert_within_caps raises
            # before a mutation could make it false; it is reported so a reader need not trust that.
            "within_caps": (self.trials_committed + n <= self.budget.max_trials
                            and self.wall_millis + wall <= self.cap_wall_millis
                            and self.gpu_millis + gpu <= self.cap_gpu_millis),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"budget": self.budget.to_dict(), "trials_committed": self.trials_committed,
                "wall_millis": self.wall_millis, "gpu_millis": self.gpu_millis,
                "reservations": {k: v.to_dict() for k, v in sorted(self.reservations.items())}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BudgetLedger":
        b = d["budget"]
        return cls(RunBudget(max_trials=b["max_trials"], max_wall_seconds=b["max_wall_seconds"],
                             max_attempts_per_trial=b.get("max_attempts_per_trial", 2),
                             max_gpu_hours=b.get("max_gpu_hours", 0.0)),
                   trials_committed=d["trials_committed"], wall_millis=d["wall_millis"],
                   gpu_millis=d["gpu_millis"],
                   reservations={k: TrialCost.from_dict(v) for k, v in d.get("reservations", {}).items()})


# --------------------------------------------------------------------------- dev-only observations

@dataclass(frozen=True)
class TrialObservation:
    """A **dev-split** screening measurement of one trial. A holdout measurement cannot exist.

    ``quality_retention`` is candidate/baseline on the quality metrics, ``harm_rate_delta_pp`` is
    the candidate's harm rate minus the baseline's in percentage points, and ``cost_units`` is the
    trial's cost in the plan's own units. These are *screening* statistics for pruning and
    selection ordering only; the authoritative decision is the S07 gate's, which uses paired
    bootstrap confidence intervals this module deliberately does not reimplement.
    """

    trial_id: str
    candidate_id: str
    quality_retention: float
    harm_rate_delta_pp: float
    cost_units: float
    n_units: int
    split: str = DEV_SPLIT

    def __post_init__(self) -> None:
        if self.split != DEV_SPLIT:
            raise HoldoutLeakRefused(
                f"the optimizer only ever sees the dev split; refused a {self.split!r} measurement "
                f"for trial {self.trial_id!r} (spec sections 12-14: the sealed holdout never feeds "
                f"optimization)")
        if not self.trial_id or not self.candidate_id:
            raise InvariantViolation("trial_id and candidate_id are required")
        for name in ("quality_retention", "harm_rate_delta_pp", "cost_units"):
            _finite(getattr(self, name), name)
        if self.quality_retention < 0 or self.cost_units < 0:
            raise InvariantViolation("quality_retention and cost_units must be non-negative")
        if isinstance(self.n_units, bool) or not isinstance(self.n_units, int) or self.n_units < 1:
            raise InvariantViolation("n_units must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {"trial_id": self.trial_id, "candidate_id": self.candidate_id, "split": self.split,
                "quality_retention": self.quality_retention,
                "harm_rate_delta_pp": self.harm_rate_delta_pp,
                "cost_units": self.cost_units, "n_units": self.n_units}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TrialObservation":
        return cls(trial_id=d["trial_id"], candidate_id=d["candidate_id"],
                   quality_retention=float(d["quality_retention"]),
                   harm_rate_delta_pp=float(d["harm_rate_delta_pp"]),
                   cost_units=float(d["cost_units"]), n_units=int(d["n_units"]),
                   split=d.get("split", DEV_SPLIT))


def assert_dev_only(cards: Iterable[ScoreCard]) -> None:
    """Refuse any non-dev ScoreCard handed to the optimizer, before it is read for anything."""
    for card in cards:
        if card.split != DEV_SPLIT:
            raise HoldoutLeakRefused(
                f"scorecard {card.spec_id!r} for {card.model_id!r} is on the {card.split!r} split; "
                f"the optimizer may only read {DEV_SPLIT!r}")


# --------------------------------------------------------------------------- ports

@dataclass(frozen=True)
class TrialRequest:
    """What an executor is asked to run. The ceilings are the budget reservation, not a hint."""

    trial_id: str
    config: TrialConfig
    semantic_key: str
    base_id: str
    base_digest: str
    attempt: int
    wall_seconds_limit: float
    gpu_hours_limit: float

    def to_dict(self) -> dict[str, Any]:
        return {"trial_id": self.trial_id, "config": self.config.to_dict(),
                "semantic_key": self.semantic_key, "base_id": self.base_id,
                "base_digest": self.base_digest, "attempt": self.attempt,
                "wall_seconds_limit": self.wall_seconds_limit, "gpu_hours_limit": self.gpu_hours_limit}


@dataclass(frozen=True)
class TrialResult:
    """An executor's answer. A failure carries no observation, a success carries a dev one."""

    reason_code: ReasonCode
    cost: TrialCost
    observation: TrialObservation | None = None
    candidate_digest: str | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.reason_code is ReasonCode.OK and self.observation is None:
            raise InvariantViolation("a successful trial must carry a dev observation")
        if self.reason_code is not ReasonCode.OK and self.observation is not None:
            raise InvariantViolation("a failed trial must not present an observation")
        if self.candidate_digest is not None and not is_digest(self.candidate_digest):
            raise InvariantViolation("candidate_digest must be a sha256 digest when given")


@runtime_checkable
class TrialExecutorPort(Protocol):
    """Runs one trial. Implemented out-of-process (S08 training / S10 fusion workers)."""

    executor_id: str

    def estimate(self, request: TrialRequest) -> TrialCost: ...
    def run(self, request: TrialRequest) -> TrialResult: ...


@runtime_checkable
class TrialCachePort(Protocol):
    """S05 result reuse by semantic key. ``requester_scope`` is enforced by the ledger."""

    def fetch(self, key: str, *, requester_scope: CacheScope) -> Mapping[str, Any] | None: ...
    def store(self, key: str, payload: Mapping[str, Any], *, requester_scope: CacheScope) -> str: ...


@runtime_checkable
class SchedulerPort(Protocol):
    """S06 admission. Satisfied by ``infrastructure.memory.scheduler.ResourceScheduler``."""

    def admit(self, request: ResourceRequest, *, holder: str) -> Any: ...
    def release(self, lease_ids: Sequence[str]) -> int: ...


# --------------------------------------------------------------------------- configuration

@dataclass(frozen=True)
class PruningRules:
    """Dev-split early pruning. Never stricter than the gate, so it cannot hide a passing candidate."""

    min_dev_quality_retention: float
    max_dev_harm_rate_delta_pp: float
    min_dev_units: int = 1
    split: str = DEV_SPLIT

    def __post_init__(self) -> None:
        if self.split != DEV_SPLIT:
            raise HoldoutLeakRefused("pruning may only read the dev split")
        _finite(self.min_dev_quality_retention, "min_dev_quality_retention")
        _finite(self.max_dev_harm_rate_delta_pp, "max_dev_harm_rate_delta_pp")
        if self.min_dev_units < 1:
            raise InvariantViolation("min_dev_units must be >= 1")

    def violations(self, obs: TrialObservation) -> tuple[str, ...]:
        if obs.split != DEV_SPLIT:  # unreachable via TrialObservation; kept as a second barrier
            raise HoldoutLeakRefused("pruning may only read the dev split")
        out: list[str] = []
        if obs.n_units < self.min_dev_units:
            out.append(f"insufficient_dev_evidence: {obs.n_units} < {self.min_dev_units} units")
        if quantize(obs.quality_retention) < quantize(self.min_dev_quality_retention):
            out.append(f"dev_quality_below_prune_floor: {obs.quality_retention} < "
                       f"{self.min_dev_quality_retention}")
        if quantize(obs.harm_rate_delta_pp) > quantize(self.max_dev_harm_rate_delta_pp):
            out.append(f"dev_harm_above_prune_ceiling: {obs.harm_rate_delta_pp} > "
                       f"{self.max_dev_harm_rate_delta_pp}")
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        return {"min_dev_quality_retention": self.min_dev_quality_retention,
                "max_dev_harm_rate_delta_pp": self.max_dev_harm_rate_delta_pp,
                "min_dev_units": self.min_dev_units, "split": self.split}


@dataclass(frozen=True)
class ResourceProfile:
    """The per-trial resource ask handed to S06 admission. An unknown estimate is not representable."""

    workload: WorkloadClass = WorkloadClass.TRAINING
    vram_bytes: int = 0
    host_ram_bytes: int = 0
    disk_bytes: int = 0
    estimate_source: EstimateSource = EstimateSource.ESTIMATED

    def __post_init__(self) -> None:
        object.__setattr__(self, "workload", WorkloadClass(self.workload))
        object.__setattr__(self, "estimate_source", EstimateSource(self.estimate_source))
        if self.estimate_source is EstimateSource.UNKNOWN:
            raise InvariantViolation(
                "an unknown resource estimate is never admissible (spec section 09, fail closed)")

    def request(self, trial_id: str, *, semantic_key_digest: str | None = None) -> ResourceRequest:
        return ResourceRequest(request_id=trial_id, workload=self.workload, vram_bytes=self.vram_bytes,
                               host_ram_bytes=self.host_ram_bytes, disk_bytes=self.disk_bytes,
                               estimate_source=self.estimate_source, semantic_key=semantic_key_digest)

    def to_dict(self) -> dict[str, Any]:
        return {"workload": self.workload.value, "vram_bytes": self.vram_bytes,
                "host_ram_bytes": self.host_ram_bytes, "disk_bytes": self.disk_bytes,
                "estimate_source": self.estimate_source.value}


@dataclass(frozen=True)
class OptimizationConfig:
    """A validated ``configs/optimization/*.json`` document."""

    config_id: str
    operation: str
    implementation: str
    runtime: str
    policy_id: str
    evaluation_protocol_id: str
    seed: int
    space: SearchSpace
    budget: RunBudget
    pruning: PruningRules
    constraints: Mapping[str, Any]
    resources: ResourceProfile
    hardware_semantics: Mapping[str, Any] = field(default_factory=dict)
    cache_class: CacheClass = CacheClass.EVALUATION
    description: str = ""
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise InvariantViolation("unsupported optimization config schema_version")
        for name in ("config_id", "operation", "implementation", "runtime", "policy_id",
                     "evaluation_protocol_id"):
            if not getattr(self, name):
                raise InvariantViolation(f"optimization config field {name!r} is required")
        object.__setattr__(self, "cache_class", CacheClass(self.cache_class))
        object.__setattr__(self, "hardware_semantics", freeze_json(dict(self.hardware_semantics)))
        object.__setattr__(self, "constraints", freeze_json(dict(self.constraints)))
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise InvariantViolation("seed must be a non-negative integer")
        # Pruning may never be stricter than the final constraints: a pruned candidate must be one
        # the acceptance gate would also have refused.
        c = thaw_json(self.constraints)
        if quantize(self.pruning.min_dev_quality_retention) > quantize(c["min_quality_retention"]):
            raise PolicyViolation(
                f"pruning floor {self.pruning.min_dev_quality_retention} is stricter than the selection "
                f"constraint {c['min_quality_retention']}; pruning would discard acceptable candidates")
        if quantize(self.pruning.max_dev_harm_rate_delta_pp) < quantize(c["max_harm_rate_delta_pp"]):
            raise PolicyViolation(
                f"pruning ceiling {self.pruning.max_dev_harm_rate_delta_pp} is stricter than the selection "
                f"constraint {c['max_harm_rate_delta_pp']}; pruning would discard acceptable candidates")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "config_id": self.config_id,
                "description": self.description, "operation": self.operation,
                "implementation": self.implementation, "runtime": self.runtime,
                "policy_id": self.policy_id, "evaluation_protocol_id": self.evaluation_protocol_id,
                "seed": self.seed, "cache_class": self.cache_class.value,
                "search": self.space.to_dict(), "budget": self.budget.to_dict(),
                "pruning": self.pruning.to_dict(), "constraints": thaw_json(self.constraints),
                "resources": self.resources.to_dict(),
                "hardware_semantics": thaw_json(self.hardware_semantics)}

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "OptimizationConfig":
        search = d["search"]
        budget = d["budget"]
        return cls(
            config_id=d["config_id"], operation=d["operation"], implementation=d["implementation"],
            runtime=d["runtime"], policy_id=d["policy_id"],
            evaluation_protocol_id=d["evaluation_protocol_id"], seed=d["seed"],
            space=SearchSpace(
                parameters=tuple(ParameterSpec(name=p["name"], values=tuple(p["values"]))
                                 for p in search["parameters"]),
                max_configurations=search["max_configurations"]),
            budget=RunBudget(max_trials=budget["max_trials"], max_wall_seconds=budget["max_wall_seconds"],
                             max_attempts_per_trial=budget.get("max_attempts_per_trial", 2),
                             max_gpu_hours=budget.get("max_gpu_hours", 0.0)),
            pruning=PruningRules(
                min_dev_quality_retention=d["pruning"]["min_dev_quality_retention"],
                max_dev_harm_rate_delta_pp=d["pruning"]["max_dev_harm_rate_delta_pp"],
                min_dev_units=d["pruning"].get("min_dev_units", 1),
                split=d["pruning"].get("split", DEV_SPLIT)),
            constraints=dict(d["constraints"]),
            resources=ResourceProfile(
                workload=d["resources"].get("workload", "training"),
                vram_bytes=d["resources"].get("vram_bytes", 0),
                host_ram_bytes=d["resources"].get("host_ram_bytes", 0),
                disk_bytes=d["resources"].get("disk_bytes", 0),
                estimate_source=d["resources"].get("estimate_source", "estimated")),
            hardware_semantics=dict(d.get("hardware_semantics", {})),
            cache_class=CacheClass(d.get("cache_class", CacheClass.EVALUATION.value)),
            description=d.get("description", ""), schema_version=d.get("schema_version", 1))


def load_optimization_config(path: Path, *, repo_root: Path | None = None) -> OptimizationConfig:
    """Load and schema-validate one optimization config. Offline, stdlib only."""
    from ..infrastructure.schema_validation import validate

    path = Path(path)
    root = Path(repo_root) if repo_root is not None else path.resolve().parents[2]
    schema = json.loads((root / CONFIG_SCHEMA_RELPATH).read_text(encoding="utf-8"))
    raw = json.loads(path.read_text(encoding="utf-8"))
    errors = validate(raw, schema)
    if errors:
        raise InvariantViolation(f"{path.name}: optimization config schema errors: {errors}")
    if raw["config_id"] != path.stem:
        raise InvariantViolation(f"{path.name}: file name must equal config_id {raw['config_id']!r}")
    return OptimizationConfig.from_dict(raw)


# --------------------------------------------------------------------------- trial records / state

class TrialCategory(str, Enum):
    """How a trial ended, for the experiment report. Orthogonal to the cache outcome."""

    COMPLETED = "completed"   # ran (or was reused) and produced a dev observation
    PRUNED = "pruned"         # dev observation violated a pruning rule
    FAILED = "failed"         # executor reported a non-OK reason code
    SKIPPED = "skipped"       # never ran: budget refusal, admission refusal, duplicate, not attempted


class CacheOutcome(str, Enum):
    OFF = "off"
    MISS = "miss"
    HIT = "hit"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class TrialRecord:
    """The immutable record of one trial. A new attempt is a new record (AGENTS.md rule 5)."""

    trial_id: str
    config: TrialConfig
    semantic_key: str
    state: TrialState
    category: TrialCategory
    reasons: tuple[str, ...] = ()
    candidate_id: str | None = None
    candidate_digest: str | None = None
    observation: TrialObservation | None = None
    reserved: TrialCost | None = None
    charged: TrialCost | None = None
    cache: CacheOutcome = CacheOutcome.NOT_APPLICABLE
    attempts: int = 0
    reason_code: ReasonCode | None = None
    lease_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.observation is not None and self.category not in (
                TrialCategory.COMPLETED, TrialCategory.PRUNED):
            raise InvariantViolation("only completed or pruned trials carry an observation")
        if self.category is TrialCategory.COMPLETED and self.observation is None:
            raise InvariantViolation("a completed trial must carry its dev observation")
        if self.category in (TrialCategory.FAILED, TrialCategory.SKIPPED, TrialCategory.PRUNED) \
                and not self.reasons:
            raise InvariantViolation(f"a {self.category.value} trial must explain itself")

    @property
    def eligible(self) -> bool:
        """Eligible for selection: completed, with a dev observation, not pruned/failed/skipped."""
        return self.category is TrialCategory.COMPLETED and self.observation is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id, "config": self.config.to_dict(),
            "config_digest": self.config.digest, "semantic_key": self.semantic_key,
            "state": self.state.value, "category": self.category.value, "reasons": list(self.reasons),
            "candidate_id": self.candidate_id, "candidate_digest": self.candidate_digest,
            "observation": self.observation.to_dict() if self.observation else None,
            "reserved": self.reserved.to_dict() if self.reserved else None,
            "charged": self.charged.to_dict() if self.charged else None,
            "cache": self.cache.value, "attempts": self.attempts,
            "reason_code": self.reason_code.value if self.reason_code else None,
            "lease_ids": list(self.lease_ids),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TrialRecord":
        return cls(
            trial_id=d["trial_id"], config=TrialConfig(d["config"]), semantic_key=d["semantic_key"],
            state=TrialState(d["state"]), category=TrialCategory(d["category"]),
            reasons=tuple(d.get("reasons", ())), candidate_id=d.get("candidate_id"),
            candidate_digest=d.get("candidate_digest"),
            observation=TrialObservation.from_dict(d["observation"]) if d.get("observation") else None,
            reserved=TrialCost.from_dict(d["reserved"]) if d.get("reserved") else None,
            charged=TrialCost.from_dict(d["charged"]) if d.get("charged") else None,
            cache=CacheOutcome(d.get("cache", "not_applicable")), attempts=int(d.get("attempts", 0)),
            reason_code=ReasonCode(d["reason_code"]) if d.get("reason_code") else None,
            lease_ids=tuple(d.get("lease_ids", ())))


@dataclass
class OptimizerState:
    """Everything needed to resume a run. Serializes to canonical JSON and back without loss."""

    config_digest: str
    space_digest: str
    base_id: str
    base_digest: str
    cursor: int
    budget: BudgetLedger
    records: dict[str, TrialRecord] = field(default_factory=dict)
    stop_reason: str | None = None
    admissions: int = 0
    admission_refusals: int = 0
    executions: int = 0
    cache_hits: int = 0

    def ordered_records(self) -> list[TrialRecord]:
        return [self.records[k] for k in sorted(self.records)]

    def eligible(self) -> list[TrialRecord]:
        return [r for r in self.ordered_records() if r.eligible]

    def counts(self) -> dict[str, int]:
        out = {c.value: 0 for c in TrialCategory}
        for r in self.ordered_records():
            out[r.category.value] += 1
        out["planned"] = len(self.records)
        out["executed"] = self.executions
        out["cache_hits"] = self.cache_hits
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "config_digest": self.config_digest,
                "space_digest": self.space_digest, "base_id": self.base_id,
                "base_digest": self.base_digest, "cursor": self.cursor,
                "budget": self.budget.to_dict(),
                "records": [r.to_dict() for r in self.ordered_records()],
                "stop_reason": self.stop_reason, "admissions": self.admissions,
                "admission_refusals": self.admission_refusals, "executions": self.executions,
                "cache_hits": self.cache_hits}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "OptimizerState":
        if d.get("schema_version") != 1:
            raise InvariantViolation("unsupported optimizer state schema_version")
        records = {r["trial_id"]: TrialRecord.from_dict(r) for r in d["records"]}
        return cls(config_digest=d["config_digest"], space_digest=d["space_digest"],
                   base_id=d["base_id"], base_digest=d["base_digest"], cursor=int(d["cursor"]),
                   budget=BudgetLedger.from_dict(d["budget"]), records=records,
                   stop_reason=d.get("stop_reason"), admissions=int(d.get("admissions", 0)),
                   admission_refusals=int(d.get("admission_refusals", 0)),
                   executions=int(d.get("executions", 0)), cache_hits=int(d.get("cache_hits", 0)))

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())


# --------------------------------------------------------------------------- the optimizer

def trial_id_for(config: TrialConfig) -> str:
    """Deterministic, collision-resistant id derived from the configuration digest."""
    return "trial-" + config.digest[len("sha256:"):][:16]


class DeterministicOptimizer:
    """Bounded, in-order search with budget accounting, dev-only pruning and S05 cache reuse.

    The search rule is deliberately boring, because it has to be reproducible: enumerate the space
    in odometer order; for each configuration, reuse a cached result if there is one, otherwise
    reserve the budget, ask S06 for resources and run one trial. A budget refusal **stops** the
    run (the refused trial and every untried configuration are reported as skipped); a resource
    refusal skips that one configuration, since a cheaper one may still be admissible.
    """

    #: Not a constructor argument on purpose: the optimizer is an optimizer-scope reader, always.
    REQUESTER_SCOPE = CacheScope.OPTIMIZER

    def __init__(self, config: OptimizationConfig, *, executor: TrialExecutorPort,
                 cache: TrialCachePort | None = None, scheduler: SchedulerPort | None = None,
                 configs: Sequence[TrialConfig] | None = None) -> None:
        self.config = config
        self.executor = executor
        self.cache = cache
        self.scheduler = scheduler
        # ``configs`` exists so a caller (or a test) can hand in an explicit, possibly repeated
        # sequence. The default is the space's own enumeration, which is duplicate-free.
        self.configs = tuple(configs) if configs is not None else config.space.enumerate()
        known = {p.name for p in config.space.parameters}
        for cfg in self.configs:
            unknown = sorted(set(cfg.to_dict()) - known)
            if unknown:
                raise InvariantViolation(f"configuration uses parameters outside the space: {unknown}")

    # ------------------------------------------------------------------ identity
    def semantic_key_for(self, cfg: TrialConfig, base_digest: str) -> str:
        """The S05 eleven-field key for one trial. Every reuse-relevant input is in it."""
        return semantic_key(
            operation=self.config.operation,
            implementation=self.config.implementation,
            runtime=self.config.runtime,
            inputs=(base_digest,),
            config=cfg.to_dict(),
            schema=self.config.schema_version,
            seed=self.config.seed,
            policy=self.config.policy_id,
            evaluation_protocol=self.config.evaluation_protocol_id,
            authorization_scope=self.REQUESTER_SCOPE.value,
            hardware_semantics=thaw_json(self.config.hardware_semantics))

    def new_state(self, *, base_id: str, base_digest: str) -> OptimizerState:
        return OptimizerState(config_digest=self.config.digest, space_digest=self.config.space.digest,
                              base_id=base_id, base_digest=base_digest, cursor=0,
                              budget=BudgetLedger(self.config.budget))

    # ------------------------------------------------------------------ run
    def _assert_same_config(self, state: OptimizerState) -> None:
        if state.config_digest != self.config.digest or state.space_digest != self.config.space.digest:
            raise InvariantViolation(
                "this state belongs to a different optimization config; refusing to resume")

    def step(self, state: OptimizerState) -> bool:
        """Run the next configuration and advance the cursor. ``False`` when nothing is left.

        Exposed so a caller can persist ``state`` between trials; :meth:`run` is just this in a loop.
        """
        self._assert_same_config(state)
        if state.cursor >= len(self.configs) or state.stop_reason is not None:
            return False
        self._one_trial(state, self.configs[state.cursor])
        state.cursor += 1
        return True

    def run(self, state: OptimizerState) -> OptimizerState:
        """Advance ``state`` to completion. Safe to call again on a resumed state."""
        self._assert_same_config(state)
        while self.step(state):
            pass
        if state.stop_reason is not None:
            self._mark_not_attempted(state)
        elif state.cursor >= len(self.configs):
            state.stop_reason = "search_space_exhausted"
        return state

    def _mark_not_attempted(self, state: OptimizerState) -> None:
        """Every configuration after a stop is reported, never silently dropped."""
        for cfg in self.configs[state.cursor:]:
            tid = trial_id_for(cfg)
            if tid in state.records:
                continue
            state.records[tid] = TrialRecord(
                trial_id=tid, config=cfg, semantic_key=self.semantic_key_for(cfg, state.base_digest),
                state=TrialState.CANCELLED, category=TrialCategory.SKIPPED,
                reasons=(f"not_attempted: {state.stop_reason}",))
        state.cursor = len(self.configs)

    def _one_trial(self, state: OptimizerState, cfg: TrialConfig) -> None:
        tid = trial_id_for(cfg)
        key = self.semantic_key_for(cfg, state.base_digest)

        if tid in state.records:
            # A repeated configuration is never executed twice. It is recorded as a duplicate on the
            # first record's reasons rather than silently dropped, and costs nothing.
            first = state.records[tid]
            state.records[tid] = replace(first, reasons=tuple(
                dict.fromkeys(first.reasons + (f"duplicate_config: {cfg.digest} already explored",))))
            return

        trial = Trial(id=tid, trial_key=key, input_ids=(state.base_id,),
                      worker_id=getattr(self.executor, "executor_id", "executor"),
                      config_digest=cfg.digest)

        if tid in state.budget.reservations:
            # A previous run died between reserve() and settle(). What that trial consumed is
            # unknowable, so the whole reservation is charged (never less) and the trial is a
            # failure. Re-running it on the strength of an unsettled reservation would be a way to
            # spend the budget twice.
            charged = state.budget.settle(tid, state.budget.reservations[tid])
            state.records[tid] = TrialRecord(
                trial_id=tid, config=cfg, semantic_key=key, state=TrialState.FAILED,
                category=TrialCategory.FAILED, reserved=charged, charged=charged,
                reasons=("interrupted: a crash left this trial's reservation unsettled; the full "
                         "reservation was charged and the trial was not re-run",),
                reason_code=ReasonCode.CANCELLED, cache=self._cache_outcome())
            return

        cached = self._fetch(key)
        if cached is not None:
            state.cache_hits += 1
            obs = TrialObservation.from_dict(cached["observation"])
            # A reused result costs nothing: no reservation, no charge, no committed trial.
            self._record_observation(state, trial, cfg, key, obs, cached.get("candidate_digest"),
                                     cache=CacheOutcome.HIT, reserved=None, charged=TrialCost(),
                                     attempts=0)
            return

        estimate = self.executor.estimate(TrialRequest(
            trial_id=tid, config=cfg, semantic_key=key, base_id=state.base_id,
            base_digest=state.base_digest, attempt=1,
            wall_seconds_limit=float(self.config.budget.max_wall_seconds),
            gpu_hours_limit=float(self.config.budget.max_gpu_hours)))
        try:
            state.budget.reserve(tid, estimate)
        except BudgetExceeded as exc:
            state.records[tid] = TrialRecord(
                trial_id=tid, config=cfg, semantic_key=key, state=TrialState.CANCELLED,
                category=TrialCategory.SKIPPED, reasons=exc.reasons, reserved=estimate,
                cache=self._cache_outcome())
            state.stop_reason = "budget_exhausted"
            return

        lease_ids: tuple[str, ...] = ()
        try:
            admitted, reasons, lease_ids = self._admit(state, tid, key)
            if not admitted:
                state.budget.release(tid)
                state.records[tid] = TrialRecord(
                    trial_id=tid, config=cfg, semantic_key=key, state=TrialState.CANCELLED,
                    category=TrialCategory.SKIPPED, reasons=reasons, reserved=estimate,
                    cache=self._cache_outcome())
                return
            self._execute(state, trial, cfg, key, estimate, lease_ids)
        finally:
            if lease_ids and self.scheduler is not None:
                self.scheduler.release(list(lease_ids))

    # ------------------------------------------------------------------ steps
    def _cache_outcome(self) -> CacheOutcome:
        return CacheOutcome.MISS if self.cache is not None else CacheOutcome.OFF

    def _fetch(self, key: str) -> Mapping[str, Any] | None:
        if self.cache is None:
            return None
        payload = self.cache.fetch(key, requester_scope=self.REQUESTER_SCOPE)
        if payload is None:
            return None
        if "observation" not in payload:
            raise InvariantViolation(f"cached trial payload for {key} has no observation")
        return payload

    def _admit(self, state: OptimizerState, trial_id: str,
               key: str) -> tuple[bool, tuple[str, ...], tuple[str, ...]]:
        if self.scheduler is None:
            return True, (), ()
        decision = self.scheduler.admit(self.config.resources.request(trial_id, semantic_key_digest=key),
                                        holder=trial_id)
        if not decision.admitted:
            state.admission_refusals += 1
            return False, tuple(f"resources_refused: {r}" for r in decision.reasons), ()
        state.admissions += 1
        return True, (), tuple(decision.lease_ids)

    def _execute(self, state: OptimizerState, trial: Trial, cfg: TrialConfig, key: str,
                 estimate: TrialCost, lease_ids: tuple[str, ...]) -> None:
        reserved = state.budget.reservations[trial.id]
        trial = trial.transition(TrialState.QUEUED)
        attempts = 0
        last: TrialResult | None = None
        while True:
            trial = trial.transition(TrialState.RUNNING)
            attempts = trial.attempt
            state.executions += 1
            last = self.executor.run(TrialRequest(
                trial_id=trial.id, config=cfg, semantic_key=key, base_id=state.base_id,
                base_digest=state.base_digest, attempt=attempts,
                wall_seconds_limit=reserved.wall_seconds, gpu_hours_limit=reserved.gpu_hours))
            if last.reason_code is ReasonCode.OK:
                break
            # Retries go through the domain lifecycle, which allows only OOM/TIMEOUT and enforces
            # the attempt budget; an exhausted or non-retryable failure ends the trial.
            failed = Attempt(trial_id=trial.id, attempt_no=attempts).finish(
                AttemptState.FAILED, last.reason_code)
            try:
                trial = trial.retry(failed, max_attempts=self.config.budget.max_attempts_per_trial)
            except IllegalTransition:
                break

        assert last is not None
        overrun: str | None = None
        try:
            charged = state.budget.settle(trial.id, last.cost)
        except BudgetOverrun as exc:
            charged = reserved
            overrun = str(exc)
            state.stop_reason = "executor_exceeded_reservation"

        if last.reason_code is not ReasonCode.OK:
            reasons = [f"{last.reason_code.value}: {last.detail}".rstrip(": ")]
            if overrun:
                reasons.append(overrun)
            state.records[trial.id] = TrialRecord(
                trial_id=trial.id, config=cfg, semantic_key=key, state=TrialState.FAILED,
                category=TrialCategory.FAILED, reasons=tuple(reasons), reserved=estimate,
                charged=charged, cache=self._cache_outcome(), attempts=attempts,
                reason_code=last.reason_code, lease_ids=lease_ids)
            return

        assert last.observation is not None
        self._store(key, last)
        self._record_observation(state, trial, cfg, key, last.observation, last.candidate_digest,
                                 cache=self._cache_outcome(), reserved=estimate, charged=charged,
                                 attempts=attempts, lease_ids=lease_ids,
                                 extra_reasons=(overrun,) if overrun else ())

    def _store(self, key: str, result: TrialResult) -> None:
        if self.cache is None:
            return
        assert result.observation is not None
        self.cache.store(key, {"observation": result.observation.to_dict(),
                               "candidate_digest": result.candidate_digest},
                         requester_scope=self.REQUESTER_SCOPE)

    def _record_observation(self, state: OptimizerState, trial: Trial, cfg: TrialConfig, key: str,
                            obs: TrialObservation, candidate_digest: str | None, *,
                            cache: CacheOutcome, reserved: TrialCost | None, charged: TrialCost,
                            attempts: int, lease_ids: tuple[str, ...] = (),
                            extra_reasons: tuple[str, ...] = ()) -> None:
        """Screen the dev observation and record the trial. Pruning reads the dev split only."""
        violations = self.config.pruning.violations(obs)
        category = TrialCategory.PRUNED if violations else TrialCategory.COMPLETED
        state_value = TrialState.REJECTED if violations else TrialState.EVALUATING
        state.records[trial.id] = TrialRecord(
            trial_id=trial.id, config=cfg, semantic_key=key, state=state_value, category=category,
            reasons=tuple(violations) + extra_reasons, candidate_id=obs.candidate_id,
            candidate_digest=candidate_digest, observation=obs, reserved=reserved, charged=charged,
            cache=cache, attempts=attempts, reason_code=ReasonCode.OK if not violations else None,
            lease_ids=lease_ids)

    # ------------------------------------------------------------------ convenience
    def optimize(self, *, base_id: str, base_digest: str) -> OptimizerState:
        return self.run(self.new_state(base_id=base_id, base_digest=base_digest))

    def __iter__(self) -> Iterator[TrialConfig]:
        return iter(self.configs)


__all__ = [
    "BudgetExceeded", "BudgetLedger", "BudgetOverrun", "CacheOutcome", "DeterministicOptimizer",
    "DEV_SPLIT", "HoldoutLeakRefused", "OptimizationConfig", "OptimizerRefused", "OptimizerState",
    "ParameterSpec", "PruningRules", "ResourceProfile", "SchedulerPort", "SearchSpace",
    "SearchSpaceTooLarge", "TrialCachePort", "TrialCategory", "TrialConfig", "TrialCost",
    "TrialExecutorPort", "TrialObservation", "TrialRecord", "TrialRequest", "TrialResult",
    "assert_dev_only", "load_optimization_config", "quantize", "trial_id_for",
]
