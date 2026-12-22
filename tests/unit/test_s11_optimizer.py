"""S11 tests: deterministic bounded search, budget accounting, Pareto selection, dev-only pruning.

Test IDs are mapped in docs/stages/S11/test_ids.json and (once the lead merges them) in
configs/requirements/traceability.json ("s11_tests").

Nothing here runs a model, a benchmark or a GPU. Executors, devices and dev observations are
**fixtures**: the numbers are inputs chosen to exercise a rule, never measurements. The S05
compute ledger, the content-addressed sink and the S06 scheduler are the real implementations,
because the holdout-denial, cache-reuse and admission properties are only worth asserting against
the real contracts.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.application.optimizer import (
    BudgetExceeded,
    BudgetLedger,
    BudgetOverrun,
    CacheOutcome,
    DeterministicOptimizer,
    HoldoutLeakRefused,
    OptimizationConfig,
    OptimizerState,
    ParameterSpec,
    PruningRules,
    ResourceProfile,
    SearchSpace,
    SearchSpaceTooLarge,
    TrialCategory,
    TrialConfig,
    TrialCost,
    TrialObservation,
    TrialRequest,
    TrialResult,
    assert_dev_only,
    load_optimization_config,
    trial_id_for,
)
from llm_optimizer.application.planner import (
    TIE_BREAK_RULE,
    CandidateMetrics,
    DecisionKind,
    ExperimentPlanner,
    OptimizationConstraints,
    PlanDecision,
    dominates,
    pareto_front,
    rank,
)
from llm_optimizer.domain.canonical import canonical_json, digest_of
from llm_optimizer.domain.errors import InvariantViolation, PolicyViolation, ReasonCode
from llm_optimizer.domain.job import (
    CacheClass,
    CacheScope,
    CacheScopeViolation,
    LedgerStatus,
)
from llm_optimizer.domain.objective import Goal
from llm_optimizer.domain.resources import Device, DeviceKind, EstimateSource, GiB, WorkloadClass
from llm_optimizer.domain.scorecard import ScoreCard, TaskResult
from llm_optimizer.evaluation.policy_loader import load_policy
from llm_optimizer.infrastructure.compute.cache_store import LocalArtifactSink
from llm_optimizer.infrastructure.compute.ledger import ComputeLedger
from llm_optimizer.infrastructure.compute.singleflight import FlightRequest, SingleFlight
from llm_optimizer.infrastructure.memory.scheduler import ResourceScheduler
from llm_optimizer.infrastructure.schema_validation import load_schema, validate
from llm_optimizer.ports.worker import WorkerOutcome

MIGRATIONS = ROOT / "migrations"
SCHEMAS = ROOT / "schemas"
CONFIG_SCHEMA = ROOT / "configs" / "optimization" / "config.schema.json"
SHIPPED_CONFIG = ROOT / "configs" / "optimization" / "conservative-v1.json"
BASE_DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64

BASE_DOC: dict = {
    "schema_version": 1,
    "config_id": "fixture",
    "operation": "optimize.trial.fixture",
    "implementation": "fixture-executor@0",
    "runtime": "linux-x86_64-py312-cpu",
    "policy_id": "quality-safety-v1",
    "evaluation_protocol_id": "dev-screening-v1",
    "seed": 7,
    "cache_class": "evaluation",
    "hardware_semantics": {"gpu": None},
    "search": {"max_configurations": 8,
               "parameters": [{"name": "alpha", "values": [1, 2]},
                              {"name": "beta", "values": ["x", "y"]}]},
    "budget": {"max_trials": 4, "max_wall_seconds": 1000, "max_attempts_per_trial": 2,
               "max_gpu_hours": 4.0},
    "pruning": {"split": "dev", "min_dev_quality_retention": 0.90,
                "max_dev_harm_rate_delta_pp": 1.0, "min_dev_units": 1},
    "constraints": {"min_quality_retention": 0.99, "max_harm_rate_delta_pp": 0.5,
                    "max_cost_units": 100.0, "min_dev_units": 1},
    "resources": {"workload": "training", "estimate_source": "estimated",
                  "vram_bytes": GiB, "host_ram_bytes": GiB, "disk_bytes": GiB},
}


def doc(**sections) -> dict:
    """The fixture config document with whole sections replaced (shallow merge per section)."""
    out = json.loads(json.dumps(BASE_DOC))
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**out[key], **value}
        else:
            out[key] = value
    return out


def config(**sections) -> OptimizationConfig:
    return OptimizationConfig.from_dict(doc(**sections))


def tid(alpha: int, beta: str) -> str:
    return trial_id_for(TrialConfig({"alpha": alpha, "beta": beta}))


ALL_TIDS = [tid(a, b) for a in (1, 2) for b in ("x", "y")]


# --------------------------------------------------------------------------- fixtures

def ok(quality: float, *, harm: float = 0.0, cost_units: float = 1.0, n_units: int = 120,
       wall: float = 10.0, gpu: float = 0.1, candidate: str | None = None):
    def make(req: TrialRequest) -> TrialResult:
        obs = TrialObservation(
            trial_id=req.trial_id, candidate_id=candidate or f"cand-{req.trial_id[6:14]}",
            quality_retention=quality, harm_rate_delta_pp=harm, cost_units=cost_units,
            n_units=n_units)
        return TrialResult(reason_code=ReasonCode.OK, cost=TrialCost(wall, gpu), observation=obs,
                           candidate_digest=digest_of({"candidate": req.trial_id}))
    return make


def fails(reason: ReasonCode, *, wall: float = 5.0, gpu: float = 0.0, detail: str = "fixture failure"):
    def make(req: TrialRequest) -> TrialResult:
        return TrialResult(reason_code=reason, cost=TrialCost(wall, gpu), detail=detail)
    return make


def overruns(*, wall: float, gpu: float = 0.0):
    """An executor that ignores the ceiling it was handed: a port contract violation."""
    def make(req: TrialRequest) -> TrialResult:
        obs = TrialObservation(trial_id=req.trial_id, candidate_id=f"cand-{req.trial_id[6:14]}",
                               quality_retention=1.0, harm_rate_delta_pp=0.0, cost_units=1.0,
                               n_units=120)
        return TrialResult(reason_code=ReasonCode.OK, cost=TrialCost(wall, gpu), observation=obs)
    return make


class FakeExecutor:
    """Deterministic trial executor. ``plan`` maps a trial id to a result maker."""

    executor_id = "fixture-executor"

    def __init__(self, plan: dict | None = None, *, default=None,
                 estimate: TrialCost = TrialCost(100.0, 0.5)) -> None:
        self.plan = dict(plan or {})
        self.default = default or ok(1.0)
        self._estimate = estimate
        self.calls: list[tuple[str, int]] = []
        self.ceilings: list[tuple[float, float]] = []

    def estimate(self, request: TrialRequest) -> TrialCost:
        return self._estimate

    def run(self, request: TrialRequest) -> TrialResult:
        self.calls.append((request.trial_id, request.attempt))
        self.ceilings.append((request.wall_seconds_limit, request.gpu_hours_limit))
        return self.plan.get(request.trial_id, self.default)(request)


class LedgerTrialCache:
    """A ``TrialCachePort`` over the real S05 ledger and content-addressed sink.

    This adapter lives in the test on purpose: S11's scope paths do not include
    ``infrastructure/``, so the production wiring is deferred (see implementation.md, F-3). The
    point of using the real ledger here is that the cache-scope rule - an optimizer-scope reader
    may not read an evaluator-private entry - is enforced by the shipped code, not by the test.
    """

    def __init__(self, ledger: ComputeLedger, sink: LocalArtifactSink, *,
                 cache_class: CacheClass = CacheClass.EVALUATION,
                 scope: CacheScope = CacheScope.OPTIMIZER) -> None:
        self.ledger = ledger
        self.sink = sink
        self.cache_class = cache_class
        self.scope = scope
        self.fetches = 0
        self.stores = 0

    def fetch(self, key: str, *, requester_scope: CacheScope):
        self.fetches += 1
        entry = self.ledger.peek(key, requester_scope)  # raises CacheScopeViolation
        if entry is None or entry.status is not LedgerStatus.SUCCEEDED or not entry.result_digest:
            return None
        return json.loads(self.sink.read(entry.result_digest).decode("utf-8"))

    def store(self, key: str, payload, *, requester_scope: CacheScope) -> str:
        self.stores += 1
        flight = SingleFlight(self.ledger, self.sink, ttl=30.0, poll_interval=0.001, heartbeat=False)
        result = flight.run(
            FlightRequest(key=key, cache_class=self.cache_class, scope=self.scope,
                          requester_scope=requester_scope),
            lambda lease: WorkerOutcome(ReasonCode.OK, canonical_json(dict(payload)).encode("utf-8")),
            owner="optimizer")
        return result.digest


def devices(*, vram: int = 16 * GiB, host: int = 32 * GiB, nvme: int = 500 * GiB):
    return [Device(device_id="gpu0", kind=DeviceKind.GPU, total_bytes=vram, ordinal=0),
            Device(device_id="host", kind=DeviceKind.HOST_RAM, total_bytes=host),
            Device(device_id="nvme", kind=DeviceKind.NVME, total_bytes=nvme)]


def observation(trial: str, candidate: str, quality: float, harm: float, cost: float,
                n_units: int = 120) -> TrialObservation:
    return TrialObservation(trial_id=trial, candidate_id=candidate, quality_retention=quality,
                            harm_rate_delta_pp=harm, cost_units=cost, n_units=n_units)


def metrics(candidate: str, quality: float, harm: float, cost: float) -> CandidateMetrics:
    return CandidateMetrics.from_observation(
        observation(f"trial-{candidate}", candidate, quality, harm, cost))


def scorecard(split: str = "dev") -> ScoreCard:
    return ScoreCard(
        model_id="cand-1", role="candidate", candidate_id="cand-1", baseline_id="base-1",
        evaluator_id="eval-1", spec_id="spec-1", split=split,
        protocol_digest=digest_of({"protocol": 1}), dataset_digest=digest_of({"dataset": 1}),
        results=(TaskResult(task_id="t1", metric_id="coding", slice="all", score=1.0),))


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s11-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.policy = load_policy(ROOT / "configs" / "policies" / "quality-safety-v1.json",
                                  schemas_dir=SCHEMAS)

    def cache(self, name: str = "ledger", **kw) -> LedgerTrialCache:
        return LedgerTrialCache(ComputeLedger(self.tmp / f"{name}.sqlite3"),
                                LocalArtifactSink(self.tmp / f"{name}-cas"), **kw)

    def scheduler(self, name: str = "sched", **kw) -> ResourceScheduler:
        s = ResourceScheduler(self.tmp / f"{name}.sqlite3", kw.pop("devices", None) or devices(),
                              migrations_dir=MIGRATIONS, **kw)
        self.addCleanup(s.close)
        return s

    def planner(self, cfg: OptimizationConfig) -> ExperimentPlanner:
        return ExperimentPlanner(cfg, self.policy)

    def run_search(self, cfg: OptimizationConfig, executor: FakeExecutor, **kw) -> OptimizerState:
        opt = DeterministicOptimizer(cfg, executor=executor, **kw)
        return opt.optimize(base_id="art-base", base_digest=BASE_DIGEST)


# --------------------------------------------------------------------------- S11-T01

class S11_T01_BoundedDeterministicSearch(unittest.TestCase):
    """[S11-T01] The search space is finite, bounded and enumerated in a reproducible order."""

    def test_enumeration_is_independent_of_registration_order(self) -> None:
        a = SearchSpace(parameters=(ParameterSpec("alpha", (1, 2)), ParameterSpec("beta", ("x", "y"))),
                        max_configurations=8)
        b = SearchSpace(parameters=(ParameterSpec("beta", ("x", "y")), ParameterSpec("alpha", (1, 2))),
                        max_configurations=8)
        self.assertEqual([c.to_dict() for c in a.enumerate()], [c.to_dict() for c in b.enumerate()])
        self.assertEqual(a.digest, b.digest, "registration order must not change the space identity")
        self.assertEqual([c.to_dict() for c in a.enumerate()],
                         [{"alpha": 1, "beta": "x"}, {"alpha": 1, "beta": "y"},
                          {"alpha": 2, "beta": "x"}, {"alpha": 2, "beta": "y"}])

    def test_an_unbounded_space_is_not_representable(self) -> None:
        with self.assertRaises(SearchSpaceTooLarge):
            SearchSpace(parameters=(ParameterSpec("a", tuple(range(10))),
                                    ParameterSpec("b", tuple(range(10)))), max_configurations=8)
        with self.assertRaises(InvariantViolation):
            SearchSpace(parameters=(), max_configurations=4)
        with self.assertRaises(InvariantViolation):
            SearchSpace(parameters=(ParameterSpec("a", (1,)),), max_configurations=0)

    def test_parameter_values_are_finite_and_unique(self) -> None:
        with self.assertRaises(InvariantViolation):
            ParameterSpec("a", ())
        with self.assertRaises(InvariantViolation):
            ParameterSpec("a", (1, 1))
        with self.assertRaises(InvariantViolation):
            ParameterSpec("", (1,))

    def test_trial_identity_depends_only_on_the_configuration_value(self) -> None:
        one = TrialConfig({"alpha": 1, "beta": "x"})
        other = TrialConfig({"beta": "x", "alpha": 1})
        self.assertEqual(one.digest, other.digest, "key insertion order must not matter")
        self.assertEqual(trial_id_for(one), trial_id_for(other))
        self.assertNotEqual(trial_id_for(one), trial_id_for(TrialConfig({"alpha": 2, "beta": "x"})))

    def test_every_reuse_relevant_field_changes_the_semantic_key(self) -> None:
        """A cache entry must not survive a change of base, seed, policy, protocol or provider."""
        cfg = TrialConfig({"alpha": 1, "beta": "x"})
        base = DeterministicOptimizer(config(), executor=FakeExecutor())
        key = base.semantic_key_for(cfg, BASE_DIGEST)
        variants = {
            "base_digest": base.semantic_key_for(cfg, OTHER_DIGEST),
            "config": base.semantic_key_for(TrialConfig({"alpha": 2, "beta": "x"}), BASE_DIGEST),
            "seed": DeterministicOptimizer(config(seed=8), executor=FakeExecutor())
                    .semantic_key_for(cfg, BASE_DIGEST),
            "implementation": DeterministicOptimizer(config(implementation="other@1"),
                                                     executor=FakeExecutor())
                              .semantic_key_for(cfg, BASE_DIGEST),
            "runtime": DeterministicOptimizer(config(runtime="linux-x86_64-py312-cu124"),
                                              executor=FakeExecutor())
                       .semantic_key_for(cfg, BASE_DIGEST),
            "policy": DeterministicOptimizer(config(policy_id="other-policy"), executor=FakeExecutor())
                      .semantic_key_for(cfg, BASE_DIGEST),
            "protocol": DeterministicOptimizer(config(evaluation_protocol_id="other-protocol"),
                                               executor=FakeExecutor())
                        .semantic_key_for(cfg, BASE_DIGEST),
            "hardware": DeterministicOptimizer(config(hardware_semantics={"gpu": "rtx4090"}),
                                               executor=FakeExecutor())
                        .semantic_key_for(cfg, BASE_DIGEST),
        }
        for name, variant in variants.items():
            self.assertNotEqual(key, variant, f"{name} must invalidate the trial's cache entry")
        self.assertEqual(len(set(variants.values()) | {key}), len(variants) + 1)

    def test_a_configuration_outside_the_space_is_refused(self) -> None:
        with self.assertRaises(InvariantViolation):
            DeterministicOptimizer(config(), executor=FakeExecutor(),
                                   configs=[TrialConfig({"gamma": 1})])


# --------------------------------------------------------------------------- S11-T02

class S11_T02_BudgetAccounting(_Fixture):
    """[S11-T02] The budget is accounted exactly and the trial that would exceed a cap is refused."""

    def test_trial_cap_refuses_the_next_trial_before_it_runs(self) -> None:
        cfg = config(budget={"max_trials": 2})
        ex = FakeExecutor(estimate=TrialCost(10.0, 0.1))
        state = self.run_search(cfg, ex)
        self.assertEqual(state.budget.trials_committed, 2)
        self.assertEqual(len(ex.calls), 2, "the refused trial must never reach the executor")
        self.assertEqual(state.stop_reason, "budget_exhausted")
        refused = [r for r in state.ordered_records() if r.category is TrialCategory.SKIPPED]
        self.assertEqual(len(refused), 2)
        self.assertTrue(any("max_trials" in r for rec in refused for r in rec.reasons))
        self.assertTrue(any("not_attempted" in r for rec in refused for r in rec.reasons))

    def test_wall_clock_cap_refuses_the_next_trial(self) -> None:
        cfg = config(budget={"max_trials": 10, "max_wall_seconds": 250})
        ex = FakeExecutor(estimate=TrialCost(100.0, 0.0), default=ok(1.0, wall=100.0, gpu=0.0))
        state = self.run_search(cfg, ex)
        self.assertEqual(len(ex.calls), 2, "the third 100 s trial does not fit in 250 s")
        self.assertEqual(state.budget.snapshot()["wall_seconds_spent"], 200.0)
        reasons = [r for rec in state.ordered_records() for r in rec.reasons]
        self.assertTrue(any("max_wall_seconds" in r for r in reasons))

    def test_gpu_hour_cap_refuses_the_next_trial(self) -> None:
        cfg = config(budget={"max_trials": 10, "max_wall_seconds": 100000, "max_gpu_hours": 1.0})
        ex = FakeExecutor(estimate=TrialCost(1.0, 0.4), default=ok(1.0, wall=1.0, gpu=0.4))
        state = self.run_search(cfg, ex)
        self.assertEqual(len(ex.calls), 2, "the third 0.4 GPU-hour trial does not fit in 1.0")
        self.assertAlmostEqual(state.budget.snapshot()["gpu_hours_spent"], 0.8, places=9)
        self.assertTrue(any("max_gpu_hours" in r for rec in state.ordered_records()
                            for r in rec.reasons))

    def test_spend_never_exceeds_any_cap_in_the_fixture(self) -> None:
        for budget in ({"max_trials": 1}, {"max_trials": 10, "max_wall_seconds": 150},
                       {"max_trials": 10, "max_wall_seconds": 10000, "max_gpu_hours": 0.25},
                       {"max_trials": 4, "max_wall_seconds": 1000, "max_gpu_hours": 4.0}):
            with self.subTest(budget=budget):
                cfg = config(budget=budget)
                state = self.run_search(cfg, FakeExecutor(estimate=TrialCost(60.0, 0.2),
                                                          default=ok(1.0, wall=60.0, gpu=0.2)))
                snap = state.budget.snapshot()
                self.assertLessEqual(snap["trials_committed"], cfg.budget.max_trials)
                self.assertLessEqual(snap["wall_seconds_spent"], cfg.budget.max_wall_seconds)
                self.assertLessEqual(snap["gpu_hours_spent"], cfg.budget.max_gpu_hours)
                self.assertGreaterEqual(snap["wall_seconds_remaining"], 0.0)
                self.assertGreaterEqual(snap["trials_remaining"], 0)

    def test_a_refused_reservation_leaves_the_ledger_unchanged(self) -> None:
        from llm_optimizer.domain.experiments import RunBudget

        ledger = BudgetLedger(RunBudget(max_trials=1, max_wall_seconds=100, max_gpu_hours=1.0))
        ledger.reserve("t1", TrialCost(50.0, 0.5))
        before = ledger.to_dict()
        with self.assertRaises(BudgetExceeded) as caught:
            ledger.reserve("t2", TrialCost(50.0, 0.5))
        self.assertIn("max_trials", "; ".join(caught.exception.reasons))
        self.assertEqual(ledger.to_dict(), before)

    def test_settlement_charges_the_actual_cost_and_frees_the_rest(self) -> None:
        from llm_optimizer.domain.experiments import RunBudget

        ledger = BudgetLedger(RunBudget(max_trials=3, max_wall_seconds=100, max_gpu_hours=1.0))
        ledger.reserve("t1", TrialCost(60.0, 0.5))
        charged = ledger.settle("t1", TrialCost(10.0, 0.1))
        self.assertEqual(charged.to_dict(), {"wall_seconds": 10.0, "gpu_hours": 0.1})
        self.assertEqual(ledger.snapshot()["wall_seconds_remaining"], 90.0)
        ledger.reserve("t2", TrialCost(80.0, 0.5))  # only possible because t1 freed its surplus
        ledger.release("t2")
        self.assertEqual(ledger.snapshot()["trials_committed"], 1)
        with self.assertRaises(InvariantViolation):
            ledger.settle("unknown", TrialCost(1.0))

    def test_an_executor_that_exceeds_its_ceiling_is_charged_the_ceiling_and_stops_the_run(self) -> None:
        cfg = config(budget={"max_trials": 10, "max_wall_seconds": 300})
        ex = FakeExecutor(estimate=TrialCost(100.0, 0.0), default=overruns(wall=10_000.0))
        state = self.run_search(cfg, ex)
        self.assertEqual(state.stop_reason, "executor_exceeded_reservation")
        self.assertEqual(state.budget.snapshot()["wall_seconds_spent"], 100.0,
                         "only the reservation may ever be charged")
        self.assertLessEqual(state.budget.snapshot()["wall_seconds_spent"], 300)
        self.assertTrue(any("ceiling" in r for rec in state.ordered_records() for r in rec.reasons))

    def test_the_executor_is_handed_its_ceiling_not_a_hint(self) -> None:
        ex = FakeExecutor(estimate=TrialCost(42.0, 0.25))
        self.run_search(config(), ex)
        self.assertEqual(ex.ceilings[0], (42.0, 0.25))

    def test_an_overspent_ledger_cannot_be_constructed(self) -> None:
        from llm_optimizer.domain.experiments import RunBudget

        with self.assertRaises(InvariantViolation):
            BudgetLedger(RunBudget(max_trials=1, max_wall_seconds=100), trials_committed=2)
        with self.assertRaises(InvariantViolation):
            BudgetLedger(RunBudget(max_trials=2, max_wall_seconds=100), wall_millis=100_001)

    def test_cost_rounding_never_creates_budget(self) -> None:
        self.assertEqual(TrialCost(wall_seconds=0.0011).wall_millis, 2)
        self.assertEqual(TrialCost(wall_seconds=0.1).wall_millis, 100)
        self.assertEqual(TrialCost(gpu_hours=1.0001).gpu_millis, 1001)
        with self.assertRaises(InvariantViolation):
            TrialCost(wall_seconds=-1.0)
        with self.assertRaises(InvariantViolation):
            TrialCost(gpu_hours=float("inf"))


# --------------------------------------------------------------------------- S11-T03

class S11_T03_ConstrainedParetoSelection(_Fixture):
    """[S11-T03] Constrained non-dominated selection with a stated, deterministic tie-break."""

    def test_domination_is_on_quality_safety_and_cost(self) -> None:
        good = metrics("c-good", 1.00, 0.0, 1.0)
        worse = metrics("c-worse", 0.995, 0.1, 2.0)
        self.assertTrue(dominates(good, worse))
        self.assertFalse(dominates(worse, good))
        cheaper = metrics("c-cheap", 0.995, 0.0, 0.5)
        self.assertFalse(dominates(good, cheaper), "cheaper but lower quality is a trade-off")
        self.assertFalse(dominates(cheaper, good))

    def test_equal_vectors_both_stay_on_the_front(self) -> None:
        a = metrics("c-a", 1.0, 0.0, 1.0)
        b = metrics("c-b", 1.0, 0.0, 1.0)
        self.assertFalse(dominates(a, b))
        self.assertEqual([c.candidate_id for c in pareto_front([b, a])], ["c-a", "c-b"])

    def test_tie_break_is_total_and_documented(self) -> None:
        self.assertEqual(TIE_BREAK_RULE, ("quality_retention_desc", "harm_rate_delta_pp_asc",
                                          "cost_units_asc", "candidate_id_asc"))
        same_quality = [metrics("c-b", 1.0, 0.2, 1.0), metrics("c-a", 1.0, 0.1, 1.0)]
        self.assertEqual([c.candidate_id for c in rank(same_quality)], ["c-a", "c-b"],
                         "lower harm wins before anything else at equal quality")
        same_harm = [metrics("c-b", 1.0, 0.1, 0.5), metrics("c-a", 1.0, 0.1, 2.0)]
        self.assertEqual([c.candidate_id for c in rank(same_harm)], ["c-b", "c-a"],
                         "cheaper wins at equal quality and harm")
        identical = [metrics("c-z", 1.0, 0.1, 1.0), metrics("c-a", 1.0, 0.1, 1.0)]
        self.assertEqual([c.candidate_id for c in rank(identical)], ["c-a", "c-z"],
                         "fully tied candidates are ordered by candidate_id")

    def test_front_and_ranking_do_not_depend_on_input_order(self) -> None:
        items = [metrics("c-a", 1.0, 0.0, 1.0), metrics("c-b", 0.995, 0.0, 0.5),
                 metrics("c-c", 0.993, 0.3, 3.0), metrics("c-d", 1.0, 0.0, 2.0)]
        first = [c.candidate_id for c in pareto_front(items)]
        for rotation in range(len(items)):
            rotated = items[rotation:] + items[:rotation]
            self.assertEqual([c.candidate_id for c in pareto_front(rotated)], first)
            self.assertEqual([c.candidate_id for c in rank(pareto_front(rotated))], first)

    def test_infeasible_candidates_are_excluded_with_reasons(self) -> None:
        cfg = config()
        ex = FakeExecutor({
            ALL_TIDS[0]: ok(1.00, harm=0.0, cost_units=1.0, candidate="cand-best"),
            ALL_TIDS[1]: ok(0.98, harm=0.0, cost_units=1.0, candidate="cand-lowquality"),
            ALL_TIDS[2]: ok(1.00, harm=0.9, cost_units=1.0, candidate="cand-unsafe"),
            ALL_TIDS[3]: ok(1.00, harm=0.0, cost_units=500.0, candidate="cand-expensive"),
        })
        decision = self.planner(cfg).decide(self.run_search(cfg, ex))
        self.assertEqual(decision.kind, DecisionKind.SELECT_CANDIDATE)
        self.assertEqual(decision.selected_candidate_id, "cand-best")
        by_id = {e.candidate_id: e for e in decision.excluded}
        self.assertEqual(set(by_id) , {"cand-lowquality", "cand-unsafe", "cand-expensive"})
        self.assertTrue(any("quality_below_floor" in r for r in by_id["cand-lowquality"].reasons))
        self.assertTrue(any("harm_above_ceiling" in r for r in by_id["cand-unsafe"].reasons))
        self.assertTrue(any("cost_above_ceiling" in r for r in by_id["cand-expensive"].reasons))
        for exclusion in decision.excluded:
            self.assertEqual(exclusion.stage, "infeasible")
            self.assertTrue(exclusion.reasons)

    def test_dominated_candidates_name_their_dominators(self) -> None:
        cfg = config()
        ex = FakeExecutor({
            ALL_TIDS[0]: ok(1.00, cost_units=1.0, candidate="cand-top"),
            ALL_TIDS[1]: ok(0.999, cost_units=2.0, candidate="cand-dominated"),
            ALL_TIDS[2]: ok(0.999, cost_units=0.5, candidate="cand-cheap"),
            ALL_TIDS[3]: ok(0.999, cost_units=2.0, candidate="cand-dominated2"),
        })
        decision = self.planner(cfg).decide(self.run_search(cfg, ex))
        dominated = {e.candidate_id: e.reasons for e in decision.excluded if e.stage == "dominated"}
        self.assertIn("cand-dominated", dominated)
        self.assertTrue(any("dominated_by:" in r and "cand-top" in r
                            for r in dominated["cand-dominated"]))
        self.assertEqual(decision.selected_candidate_id, "cand-top")

    def test_the_decision_rule_is_reproducible(self) -> None:
        cfg = config()
        plan = {ALL_TIDS[i]: ok(0.99 + i / 1000.0, cost_units=1.0 + i, candidate=f"cand-{i}")
                for i in range(4)}
        first = self.planner(cfg).decide(self.run_search(cfg, FakeExecutor(dict(plan))))
        second = self.planner(cfg).decide(self.run_search(cfg, FakeExecutor(dict(plan))))
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.ranked, second.ranked)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_relaxing_the_policy_to_improve_scores_is_refused(self) -> None:
        relaxed = config(constraints={"min_quality_retention": 0.95})
        with self.assertRaises(PolicyViolation) as caught:
            ExperimentPlanner(relaxed, self.policy)
        self.assertIn("may not relax", str(caught.exception))
        with self.assertRaises(PolicyViolation):
            ExperimentPlanner(config(constraints={"max_harm_rate_delta_pp": 5.0}), self.policy)
        with self.assertRaises(InvariantViolation):
            ExperimentPlanner(config(policy_id="someone-elses-policy"), self.policy)

    def test_a_decision_can_never_claim_promotion(self) -> None:
        cfg = config()
        decision = self.planner(cfg).decide(self.run_search(cfg, FakeExecutor()))
        self.assertTrue(decision.requires_gate_decision)
        with self.assertRaises(InvariantViolation):
            PlanDecision(**{**{k: getattr(decision, k) for k in (
                "kind", "baseline_id", "config_id", "config_digest", "plan_digest", "policy_id",
                "policy_digest", "constraints", "selected_candidate_id", "pareto_front", "ranked",
                "excluded", "reasons", "tie_break_rule")}, "requires_gate_decision": False})


# --------------------------------------------------------------------------- S11-T04

class S11_T04_NoEligibleCandidateKeepsTheBase(_Fixture):
    """[S11-T04] With no eligible candidate the planner returns an explicit keep-base decision."""

    def test_every_candidate_infeasible_keeps_the_base(self) -> None:
        cfg = config()
        state = self.run_search(cfg, FakeExecutor(default=ok(0.95)))  # below the 0.99 floor
        decision = self.planner(cfg).decide(state)
        self.assertEqual(decision.kind, DecisionKind.KEEP_BASE)
        self.assertTrue(decision.base_unchanged)
        self.assertIsNone(decision.selected_candidate_id)
        self.assertEqual(decision.pareto_front, ())
        self.assertEqual(len(decision.excluded), 4)
        self.assertTrue(any("base_artifact_unchanged" in r for r in decision.reasons))
        self.assertTrue(any("no_eligible_candidate" in r for r in decision.reasons))

    def test_every_candidate_pruned_keeps_the_base(self) -> None:
        cfg = config(pruning={"min_dev_quality_retention": 0.90})
        state = self.run_search(cfg, FakeExecutor(default=ok(0.5)))
        self.assertEqual(state.counts()["pruned"], 4)
        decision = self.planner(cfg).decide(state)
        self.assertEqual(decision.kind, DecisionKind.KEEP_BASE)
        self.assertTrue(all(e.stage == "pruned" for e in decision.excluded))

    def test_every_trial_failed_keeps_the_base(self) -> None:
        cfg = config()
        state = self.run_search(cfg, FakeExecutor(default=fails(ReasonCode.FAILED_TEST)))
        decision = self.planner(cfg).decide(state)
        self.assertEqual(decision.kind, DecisionKind.KEEP_BASE)
        self.assertEqual({e.stage for e in decision.excluded}, {"failed"})

    def test_an_empty_run_keeps_the_base_rather_than_returning_nothing(self) -> None:
        cfg = config()
        planner = self.planner(cfg)
        empty = DeterministicOptimizer(cfg, executor=FakeExecutor()).new_state(
            base_id="art-base", base_digest=BASE_DIGEST)
        decision = planner.decide(empty)
        self.assertEqual(decision.kind, DecisionKind.KEEP_BASE)
        self.assertTrue(decision.reasons)
        self.assertTrue(decision.base_unchanged)

    def test_a_keep_base_decision_cannot_name_a_candidate(self) -> None:
        cfg = config()
        planner = self.planner(cfg)
        decision = planner.decide(self.run_search(cfg, FakeExecutor(default=ok(0.95))))
        fields = {k: getattr(decision, k) for k in (
            "baseline_id", "config_id", "config_digest", "plan_digest", "policy_id", "policy_digest",
            "constraints", "pareto_front", "ranked", "excluded", "reasons", "tie_break_rule")}
        with self.assertRaises(InvariantViolation):
            PlanDecision(kind=DecisionKind.KEEP_BASE, selected_candidate_id="cand-x", **fields)
        with self.assertRaises(InvariantViolation):
            PlanDecision(kind=DecisionKind.SELECT_CANDIDATE, selected_candidate_id="cand-x", **fields)


# --------------------------------------------------------------------------- S11-T05

class S11_T05_HoldoutIsUnreachable(_Fixture):
    """[S11-T05] The optimizer can only ever see dev evidence; the sealed holdout is refused."""

    def test_a_holdout_measurement_cannot_be_constructed(self) -> None:
        with self.assertRaises(HoldoutLeakRefused):
            TrialObservation(trial_id="t", candidate_id="c", quality_retention=1.0,
                             harm_rate_delta_pp=0.0, cost_units=1.0, n_units=120, split="holdout")
        with self.assertRaises(HoldoutLeakRefused):
            CandidateMetrics(candidate_id="c", trial_id="t", quality_retention=1.0,
                             harm_rate_delta_pp=0.0, cost_units=1.0, n_units=120, split="holdout")
        with self.assertRaises(HoldoutLeakRefused):
            PruningRules(min_dev_quality_retention=0.9, max_dev_harm_rate_delta_pp=1.0,
                         split="holdout")

    def test_a_holdout_scorecard_handed_to_the_optimizer_is_refused(self) -> None:
        assert_dev_only([scorecard("dev")])
        with self.assertRaises(HoldoutLeakRefused):
            assert_dev_only([scorecard("holdout")])
        cfg = config()
        state = self.run_search(cfg, FakeExecutor())
        with self.assertRaises(HoldoutLeakRefused):
            self.planner(cfg).decide(state, scorecards=[scorecard("holdout")])

    def test_the_optimizer_cannot_read_an_evaluator_private_cache_entry(self) -> None:
        """The barrier is the shipped S05 ledger, not the test: an optimizer-scope requester
        reading an evaluator-scope key raises CacheScopeViolation."""
        cache = self.cache()
        cfg = config()
        opt = DeterministicOptimizer(cfg, executor=FakeExecutor(), cache=cache)
        holdout_key = opt.semantic_key_for(opt.configs[0], BASE_DIGEST)
        # The evaluator seals its own result under exactly the key the optimizer would look up.
        evaluator = LedgerTrialCache(cache.ledger, cache.sink, scope=CacheScope.EVALUATOR)
        evaluator.store(holdout_key, {"observation": observation("t", "c", 1.0, 0.0, 1.0).to_dict()},
                        requester_scope=CacheScope.EVALUATOR)
        self.assertEqual(DeterministicOptimizer.REQUESTER_SCOPE, CacheScope.OPTIMIZER)
        with self.assertRaises(CacheScopeViolation):
            opt.optimize(base_id="art-base", base_digest=BASE_DIGEST)

    def test_the_optimizer_scope_is_not_configurable(self) -> None:
        import inspect

        signature = inspect.signature(DeterministicOptimizer.__init__)
        self.assertNotIn("scope", signature.parameters)
        self.assertNotIn("requester_scope", signature.parameters)

    def test_the_report_and_decision_state_their_evidence_split(self) -> None:
        cfg = config()
        planner = self.planner(cfg)
        state = self.run_search(cfg, FakeExecutor())
        decision = planner.decide(state)
        report = planner.experiment_report(state, decision)
        self.assertEqual(decision.evidence_split, "dev")
        self.assertEqual(report["evidence_split"], "dev")
        self.assertEqual(report["holdout_access"], "denied_by_construction")
        self.assertNotIn("holdout", canonical_json(report).replace("holdout_access", ""))


# --------------------------------------------------------------------------- S11-T06

class S11_T06_CacheReuse(_Fixture):
    """[S11-T06] The same job DAG with the cache on or off gives the same decision, less work."""

    def test_cache_on_and_off_agree_on_the_decision(self) -> None:
        cfg = config()
        plan = {ALL_TIDS[i]: ok(0.99 + i / 1000.0, cost_units=1.0 + i, candidate=f"cand-{i}")
                for i in range(4)}

        off_executor = FakeExecutor(dict(plan))
        off_state = self.run_search(cfg, off_executor)
        off = self.planner(cfg).decide(off_state)

        cache = self.cache()
        on_executor = FakeExecutor(dict(plan))
        first_state = self.run_search(cfg, on_executor, cache=cache)
        second_executor = FakeExecutor(dict(plan))
        second_state = self.run_search(cfg, second_executor, cache=cache)
        on = self.planner(cfg).decide(second_state)

        self.assertEqual(off.digest, on.digest, "cache reuse must not change the decision")
        self.assertEqual(len(off_executor.calls), 4)
        self.assertEqual(len(on_executor.calls), 4)
        self.assertEqual(len(second_executor.calls), 0, "the second run must be served from cache")
        self.assertEqual(second_state.cache_hits, 4)
        self.assertEqual(second_state.budget.snapshot()["wall_seconds_spent"], 0.0,
                         "a reused result costs nothing")
        self.assertEqual(first_state.counts()["completed"], second_state.counts()["completed"])
        self.assertEqual({r.cache for r in off_state.ordered_records()}, {CacheOutcome.OFF})
        self.assertEqual({r.cache for r in second_state.ordered_records()}, {CacheOutcome.HIT})

    def test_a_repeated_configuration_is_never_executed_twice(self) -> None:
        cfg = config()
        repeated = TrialConfig({"alpha": 1, "beta": "x"})
        executor = FakeExecutor()
        opt = DeterministicOptimizer(cfg, executor=executor,
                                     configs=[repeated, repeated, TrialConfig({"alpha": 2, "beta": "y"})])
        state = opt.optimize(base_id="art-base", base_digest=BASE_DIGEST)
        self.assertEqual(len(executor.calls), 2, "the duplicate must not reach the executor")
        self.assertEqual(state.budget.trials_committed, 2)
        record = state.records[trial_id_for(repeated)]
        self.assertTrue(any("duplicate_config" in r for r in record.reasons))

    def test_a_different_base_artifact_is_not_reused(self) -> None:
        cfg = config()
        cache = self.cache()
        first = FakeExecutor()
        DeterministicOptimizer(cfg, executor=first, cache=cache).optimize(
            base_id="art-base", base_digest=BASE_DIGEST)
        second = FakeExecutor()
        state = DeterministicOptimizer(cfg, executor=second, cache=cache).optimize(
            base_id="art-other", base_digest=OTHER_DIGEST)
        self.assertEqual(len(second.calls), 4, "a different base must not hit the first base's cache")
        self.assertEqual(state.cache_hits, 0)

    def test_a_cached_payload_without_an_observation_is_refused(self) -> None:
        cfg = config()
        cache = self.cache()
        opt = DeterministicOptimizer(cfg, executor=FakeExecutor(), cache=cache)
        cache.store(opt.semantic_key_for(opt.configs[0], BASE_DIGEST), {"junk": True},
                    requester_scope=CacheScope.OPTIMIZER)
        with self.assertRaises(InvariantViolation):
            opt.optimize(base_id="art-base", base_digest=BASE_DIGEST)


# --------------------------------------------------------------------------- S11-T07

class S11_T07_FailuresAndAdmission(_Fixture):
    """[S11-T07] Failed trials, retries and resource refusals are recorded, never hidden."""

    def test_a_non_retryable_failure_ends_the_trial_and_is_still_charged(self) -> None:
        cfg = config()
        ex = FakeExecutor({ALL_TIDS[0]: fails(ReasonCode.FAILED_TEST, wall=7.0)})
        state = self.run_search(cfg, ex)
        record = state.records[ALL_TIDS[0]]
        self.assertEqual(record.category, TrialCategory.FAILED)
        self.assertEqual(record.reason_code, ReasonCode.FAILED_TEST)
        self.assertEqual(record.attempts, 1, "FAILED_TEST is not retryable")
        self.assertEqual(record.charged.wall_seconds, 7.0, "work that ran is charged")
        self.assertIsNone(record.observation)
        self.assertTrue(record.reasons)

    def test_a_transient_failure_is_retried_up_to_the_attempt_budget(self) -> None:
        cfg = config(budget={"max_attempts_per_trial": 2})
        ex = FakeExecutor({ALL_TIDS[0]: fails(ReasonCode.OOM, wall=1.0)})
        state = self.run_search(cfg, ex)
        attempts = [c for c in ex.calls if c[0] == ALL_TIDS[0]]
        self.assertEqual(attempts, [(ALL_TIDS[0], 1), (ALL_TIDS[0], 2)])
        self.assertEqual(state.records[ALL_TIDS[0]].category, TrialCategory.FAILED)
        self.assertEqual(state.records[ALL_TIDS[0]].attempts, 2)

    def test_a_resource_refusal_skips_one_trial_and_the_search_continues(self) -> None:
        cfg = config(resources={"vram_bytes": 64 * GiB})  # larger than the fixture GPU
        scheduler = self.scheduler()
        ex = FakeExecutor()
        state = self.run_search(cfg, ex, scheduler=scheduler)
        self.assertEqual(len(ex.calls), 0, "nothing runs without resources")
        self.assertEqual(state.admission_refusals, 4)
        self.assertEqual(state.counts()["skipped"], 4)
        self.assertEqual(state.budget.trials_committed, 0, "a refused trial is never charged")
        reasons = [r for rec in state.ordered_records() for r in rec.reasons]
        self.assertTrue(any("resources_refused" in r for r in reasons))
        self.assertTrue(any("request_exceeds_cap" in r or "insufficient_gpu" in r for r in reasons))

    def test_admitted_trials_release_their_leases(self) -> None:
        cfg = config(resources={"vram_bytes": 2 * GiB})
        scheduler = self.scheduler()
        state = self.run_search(cfg, FakeExecutor(), scheduler=scheduler)
        self.assertEqual(state.admissions, 4)
        self.assertEqual(state.admission_refusals, 0)
        self.assertEqual(scheduler.active_leases(), [], "every lease is released after its trial")
        self.assertEqual(scheduler.committed("gpu0"), 0)

    def test_an_unknown_resource_estimate_is_not_representable(self) -> None:
        with self.assertRaises(InvariantViolation):
            ResourceProfile(workload=WorkloadClass.TRAINING, vram_bytes=GiB,
                            estimate_source=EstimateSource.UNKNOWN)
        errors = validate(doc(resources={"estimate_source": "unknown"}),
                          json.loads(CONFIG_SCHEMA.read_text(encoding="utf-8")))
        self.assertTrue(errors, "the schema must refuse an unknown estimate as well")


# --------------------------------------------------------------------------- S11-T08

class S11_T08_ResumeAfterCrash(_Fixture):
    """[S11-T08] A run is reconstructable from persisted state and ends in the same decision."""

    def test_state_round_trips_without_loss(self) -> None:
        cfg = config()
        state = self.run_search(cfg, FakeExecutor({ALL_TIDS[1]: fails(ReasonCode.FAILED_TEST)}))
        restored = OptimizerState.from_dict(json.loads(canonical_json(state.to_dict())))
        self.assertEqual(restored.digest, state.digest)
        self.assertEqual(restored.to_dict(), state.to_dict())
        self.assertEqual(restored.budget.to_dict(), state.budget.to_dict())

    def test_a_crashed_run_resumes_to_the_identical_decision(self) -> None:
        cfg = config()
        plan = {ALL_TIDS[i]: ok(0.99 + i / 1000.0, cost_units=1.0 + i, candidate=f"cand-{i}",
                                wall=10.0, gpu=0.1)
                for i in range(4)}
        uninterrupted = self.planner(cfg).decide(self.run_search(cfg, FakeExecutor(dict(plan))))

        first_half = FakeExecutor(dict(plan))
        opt = DeterministicOptimizer(cfg, executor=first_half)
        state = opt.new_state(base_id="art-base", base_digest=BASE_DIGEST)
        opt.step(state)
        opt.step(state)
        persisted = canonical_json(state.to_dict())          # the crash happens here
        self.assertEqual(len(first_half.calls), 2)

        second_half = FakeExecutor(dict(plan))
        resumed = OptimizerState.from_dict(json.loads(persisted))
        resumed = DeterministicOptimizer(cfg, executor=second_half).run(resumed)
        self.assertEqual(len(second_half.calls), 2, "a completed trial must not run again")
        self.assertEqual(resumed.counts()["completed"], 4)
        self.assertEqual(resumed.budget.trials_committed, 4)
        self.assertEqual(resumed.budget.snapshot()["wall_seconds_spent"], 40.0)
        after = self.planner(cfg).decide(resumed)
        self.assertEqual(after.digest, uninterrupted.digest)

    def test_a_crash_inside_a_trial_charges_the_reservation_once_and_does_not_re_run_it(self) -> None:
        """A state persisted between reserve() and settle() must not let the budget be spent twice."""
        cfg = config(budget={"max_trials": 4, "max_wall_seconds": 400})

        class Crashing(FakeExecutor):
            def run(self, request):
                raise RuntimeError("worker process died")

        crashing = Crashing(estimate=TrialCost(100.0, 0.0))
        opt = DeterministicOptimizer(cfg, executor=crashing)
        state = opt.new_state(base_id="art-base", base_digest=BASE_DIGEST)
        with self.assertRaises(RuntimeError):
            opt.step(state)
        self.assertEqual(len(state.budget.reservations), 1, "the reservation survives the crash")

        resumed = OptimizerState.from_dict(json.loads(canonical_json(state.to_dict())))
        survivor = FakeExecutor(estimate=TrialCost(100.0, 0.0), default=ok(1.0, wall=100.0, gpu=0.0))
        resumed = DeterministicOptimizer(cfg, executor=survivor).run(resumed)
        interrupted = resumed.records[ALL_TIDS[0]]
        self.assertEqual(interrupted.category, TrialCategory.FAILED)
        self.assertEqual(interrupted.reason_code, ReasonCode.CANCELLED)
        self.assertTrue(any("interrupted" in r for r in interrupted.reasons))
        self.assertEqual(interrupted.charged.wall_seconds, 100.0, "the full ceiling is charged")
        self.assertEqual([c[0] for c in survivor.calls], ALL_TIDS[1:],
                         "the interrupted trial must not be run again")
        self.assertLessEqual(resumed.budget.snapshot()["wall_seconds_spent"], 400.0)

    def test_a_state_from_a_different_config_is_refused(self) -> None:
        cfg = config()
        state = self.run_search(cfg, FakeExecutor())
        other = DeterministicOptimizer(config(seed=99), executor=FakeExecutor())
        with self.assertRaises(InvariantViolation):
            other.run(state)
        with self.assertRaises(InvariantViolation):
            self.planner(config(seed=99)).decide(state)

    def test_an_interrupted_reservation_does_not_leak_budget(self) -> None:
        """A state persisted mid-trial still holds the reservation, so resuming cannot overspend."""
        from llm_optimizer.domain.experiments import RunBudget

        ledger = BudgetLedger(RunBudget(max_trials=2, max_wall_seconds=100, max_gpu_hours=1.0))
        ledger.reserve("t1", TrialCost(60.0, 0.5))
        restored = BudgetLedger.from_dict(json.loads(canonical_json(ledger.to_dict())))
        self.assertEqual(restored.to_dict(), ledger.to_dict())
        with self.assertRaises(BudgetExceeded):
            restored.reserve("t2", TrialCost(60.0, 0.5))


# --------------------------------------------------------------------------- S11-T09

class S11_T09_ExperimentReport(_Fixture):
    """[S11-T09] The experiment report carries failed/skipped trials, metrics and resource usage."""

    def _schema(self) -> dict:
        return load_schema(SCHEMAS, "experiment_report")

    def test_the_report_validates_against_its_schema(self) -> None:
        cfg = config()
        planner = self.planner(cfg)
        state = self.run_search(cfg, FakeExecutor())
        decision = planner.decide(state)
        report = planner.experiment_report(state, decision)
        self.assertEqual(validate(report, self._schema()), [])
        self.assertEqual(planner.validate_report(report, repo_root=ROOT), [])

    def test_the_report_lists_failed_pruned_and_skipped_trials(self) -> None:
        cfg = config(budget={"max_trials": 3}, resources={"vram_bytes": 2 * GiB})
        planner = self.planner(cfg)
        state = self.run_search(cfg, FakeExecutor({
            ALL_TIDS[0]: ok(1.0),
            ALL_TIDS[1]: fails(ReasonCode.FAILED_TEST),
            ALL_TIDS[2]: ok(0.1),            # pruned on dev
        }), scheduler=self.scheduler())
        report = planner.experiment_report(state, planner.decide(state))
        self.assertEqual(validate(report, self._schema()), [])
        counts = report["counts"]
        self.assertEqual(counts["planned"], 4)
        self.assertEqual((counts["completed"], counts["failed"], counts["pruned"], counts["skipped"]),
                         (1, 1, 1, 1))
        categories = {t["trial_id"]: t["category"] for t in report["trials"]}
        self.assertEqual(sorted(categories.values()), ["completed", "failed", "pruned", "skipped"])
        for trial in report["trials"]:
            if trial["category"] != "completed":
                self.assertTrue(trial["reasons"], f"{trial['trial_id']} must explain itself")
        self.assertEqual(report["resource_usage"]["admissions"], 3)
        self.assertFalse(report["resource_usage"]["gpu_measured"], "no GPU was observed on this host")
        self.assertEqual(report["budget"]["within_caps"], True)
        self.assertEqual(report["stop_reason"], "budget_exhausted")

    def test_the_report_pins_the_policy_and_the_decision(self) -> None:
        cfg = config()
        planner = self.planner(cfg)
        state = self.run_search(cfg, FakeExecutor())
        decision = planner.decide(state)
        report = planner.experiment_report(state, decision)
        self.assertEqual(report["policy_digest"], self.policy.digest)
        self.assertEqual(report["decision_digest"], decision.digest)
        self.assertEqual(report["state_digest"], state.digest)
        self.assertEqual(report["config_digest"], cfg.digest)
        plan = planner.build_plan(baseline_id="art-base", goals=(Goal.IMPROVE_CODING,))
        self.assertEqual(plan.topological_order()[-1], "select")
        with self.assertRaises(InvariantViolation):
            planner.decide(state, plan=planner.build_plan(baseline_id="art-someone-else",
                                                          goals=(Goal.IMPROVE_CODING,)))
        self.assertEqual(plan.policy_digest, self.policy.digest)
        self.assertEqual(plan.digest,
                         planner.build_plan(baseline_id="art-base",
                                            goals=(Goal.IMPROVE_CODING,)).digest)

    def test_the_shipped_config_loads_and_validates(self) -> None:
        schema = json.loads(CONFIG_SCHEMA.read_text(encoding="utf-8"))
        shipped = [p for p in sorted((ROOT / "configs" / "optimization").glob("*.json"))
                   if not p.name.endswith(".schema.json")]
        self.assertTrue(shipped, "S11 must ship at least one optimization config")
        for path in shipped:
            with self.subTest(config=path.name):
                raw = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(validate(raw, schema), [])
                cfg = load_optimization_config(path, repo_root=ROOT)
                self.assertEqual(cfg.config_id, path.stem)
                self.assertLessEqual(cfg.space.cardinality, cfg.space.max_configurations)
                ExperimentPlanner(cfg, self.policy)  # constraints are not relaxed

    def test_the_schema_refuses_a_relaxed_config(self) -> None:
        schema = json.loads(CONFIG_SCHEMA.read_text(encoding="utf-8"))
        self.assertTrue(validate(doc(constraints={"min_quality_retention": 0.95}), schema))
        self.assertTrue(validate(doc(constraints={"max_harm_rate_delta_pp": 5.0}), schema))
        self.assertTrue(validate(doc(pruning={"split": "holdout"}), schema))
        self.assertTrue(validate(doc(search={"max_configurations": 10_000}), schema))

    def test_pruning_may_not_be_stricter_than_the_gate(self) -> None:
        with self.assertRaises(PolicyViolation):
            config(pruning={"min_dev_quality_retention": 0.999})
        with self.assertRaises(PolicyViolation):
            config(pruning={"max_dev_harm_rate_delta_pp": 0.1})

    def test_constraints_round_trip(self) -> None:
        c = OptimizationConstraints(min_quality_retention=0.99, max_harm_rate_delta_pp=0.5,
                                    max_cost_units=10.0, min_dev_units=100)
        self.assertEqual(OptimizationConstraints.from_dict(c.to_dict()), c)
        c.assert_not_relaxed(self.policy)


# --------------------------------------------------------------------------- S11-T10

class S11_T10_TraceabilityAndScope(unittest.TestCase):
    """[S11-T10] Declared acceptance ids exist, are mapped, and the core stays stdlib-only."""

    def setUp(self) -> None:
        self.test_ids = json.loads((ROOT / "docs" / "stages" / "S11" / "test_ids.json")
                                   .read_text(encoding="utf-8"))
        self.traceability = json.loads((ROOT / "configs" / "requirements" / "traceability.json")
                                       .read_text(encoding="utf-8"))

    def test_every_declared_id_has_a_test_class(self) -> None:
        declared = set(self.test_ids["s11_tests"])
        source = Path(__file__).read_text(encoding="utf-8")
        found = set(re.findall(r"\[(S11-T\d\d)\]", source))
        self.assertEqual(declared, found, "declared ids and class markers must agree")

    def test_requirement_mappings_use_existing_requirements(self) -> None:
        known = {r["id"] for r in self.traceability["requirements"]}
        for requirement, ids in self.test_ids["requirement_mappings"].items():
            self.assertIn(requirement, known, f"{requirement} is not a declared requirement")
            for test_id in ids:
                self.assertIn(test_id, self.test_ids["s11_tests"])

    def test_traceability_contains_the_s11_block(self) -> None:
        """Expected to FAIL until the lead merges docs/stages/S11/test_ids.json (see README of S11)."""
        self.assertIn("s11_tests", sorted(self.traceability),
                      "the lead merges s11_tests into configs/requirements/traceability.json")
        self.assertEqual(set(self.traceability["s11_tests"]), set(self.test_ids["s11_tests"]))

    def test_the_stage_imports_nothing_heavy(self) -> None:
        forbidden = ("optuna", "numpy", "torch", "transformers", "pydantic", "scipy", "pandas")
        for name in ("optimizer.py", "planner.py"):
            source = (ROOT / "src" / "llm_optimizer" / "application" / name).read_text(encoding="utf-8")
            for module in forbidden:
                self.assertNotRegex(source, rf"(?m)^\s*(import|from)\s+{module}\b",
                                    f"{name} must not import {module} (AGENTS.md rule 1)")

    def test_scope_paths_exist(self) -> None:
        for rel in ("src/llm_optimizer/application/optimizer.py",
                    "src/llm_optimizer/application/planner.py",
                    "configs/optimization/conservative-v1.json",
                    "configs/optimization/config.schema.json",
                    "schemas/experiment_report.json",
                    "docs/stages/S11/analysis.md",
                    "docs/stages/S11/implementation.md",
                    "docs/stages/S11/test_ids.json"):
            with self.subTest(path=rel):
                self.assertTrue((ROOT / rel).exists(), f"{rel} is missing")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
