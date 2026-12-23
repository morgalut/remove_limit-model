"""Turn a route trace into an executable, shared-work DAG (vendor integration, stage S15).

The missing link. ``application/route.py`` already decides which methods should run and, in
``RouteTrace.shared_operations``, which upstream operations their selected candidates have in
common — ``load_model_weights``, ``baseline_eval``, ``tokenize``, ``dataset_prep``. Nothing
consumed that. Every capability would have reloaded the same weights and re-run the same baseline,
which on a model of any size is the dominant cost of a multi-method run.

This module builds the plan that shares them. For a route with five runnable merge methods over one
base model, ``load_safetensors_index`` and ``baseline_eval`` each become a single node with five
consumers rather than five copies: the DAG's own structural deduplication (identical semantic keys
collapse) does the work, and the plan records the saving so it can be checked rather than claimed.

Three joins happen here and nowhere else:

* **what** — ``RouteTrace`` entry with outcome ``runnable``;
* **how** — ``infrastructure/adapters/dispatch.py`` names the worker package;
* **where** — ``infrastructure/runtime/environments.py`` names the interpreter allowed to host it.

A unit is executable only when all three answer. If any refuses, the unit is ``blocked`` with that
refusal attached, and planning still succeeds: a plan that explains why four of five methods cannot
run is the useful artifact, and the S12 rule that a plan is worth having even when the answer is
"nothing runs" applies here too.

Planning is pure: it reads, it decides, it starts nothing. Execution is a separate call, so a
reviewer can diff a plan without a process ever having been created.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Protocol, runtime_checkable

from ..domain.artifacts import ArtifactRef
from ..domain.canonical import digest_of
from ..domain.capability import Capability
from ..domain.dag import Dag, DagNode, OutputSpec
from ..domain.errors import InvariantViolation, ReasonCode
from ..domain.job import CacheClass, Determinism
from ..infrastructure.adapters.dispatch import Dispatch, dispatch_for
from ..infrastructure.runtime.environments import EnvironmentResolution, EnvironmentResolver
from .route import Outcome as RouteOutcome
from .route import RouteTrace

#: Shared operation -> (cache class, output kind). Operations the capability contracts name.
#: A shared operation produces one artifact consumed by many capabilities; the kind decides which
#: cache class governs reuse, so an evaluation is never reused under model-artifact rules.
SHARED_OPERATION_KINDS: dict[str, tuple[CacheClass, str]] = {
    "load_model_weights": (CacheClass.MODEL_ARTIFACT, "model"),
    "load_safetensors_index": (CacheClass.MODEL_ARTIFACT, "model"),
    "baseline_eval": (CacheClass.EVALUATION, "scorecard"),
    "generate_predictions": (CacheClass.TEACHER_OUTPUTS, "dataset"),
    "dataset_prep": (CacheClass.PREPARED_DATASET, "dataset"),
    "tokenize": (CacheClass.PREPARED_DATASET, "dataset"),
}


class UnitState(str, Enum):
    """Whether a planned unit can be started."""

    EXECUTABLE = "executable"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class WorkUnit:
    """One capability's planned execution, with the three joins resolved or refused."""

    capability_id: str
    implementation_id: str
    node_id: str
    state: UnitState
    dispatch: Dispatch
    resolution: EnvironmentResolution
    shared_operation_ids: tuple[str, ...]
    blocked_by: str = ""
    detail: str = ""

    @property
    def executable(self) -> bool:
        return self.state is UnitState.EXECUTABLE

    def to_dict(self) -> dict[str, Any]:
        return {"capability_id": self.capability_id, "implementation_id": self.implementation_id,
                "node_id": self.node_id, "state": self.state.value,
                "dispatch": self.dispatch.to_dict(), "resolution": self.resolution.to_dict(),
                "shared_operation_ids": list(self.shared_operation_ids),
                "blocked_by": self.blocked_by, "detail": self.detail}


@dataclass(frozen=True)
class SharedNode:
    """An upstream operation executed once and reused by several capabilities."""

    node_id: str
    operation: str
    consumers: tuple[str, ...]
    semantic_key: str

    @property
    def saved_executions(self) -> int:
        """Executions avoided by sharing: one run serves ``len(consumers)`` consumers."""
        return max(0, len(self.consumers) - 1)

    def to_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "operation": self.operation,
                "consumers": list(self.consumers), "semantic_key": self.semantic_key,
                "executions": 1, "saved_executions": self.saved_executions}


@dataclass(frozen=True)
class ExecutionPlan:
    """A deterministic, content-addressed plan. Starting nothing is a valid outcome."""

    base: ArtifactRef
    units: tuple[WorkUnit, ...]
    shared: tuple[SharedNode, ...]
    dag: Dag = field(repr=False)
    route_digest: str = ""
    environment_digest: str = ""

    @property
    def executable_units(self) -> tuple[WorkUnit, ...]:
        return tuple(u for u in self.units if u.executable)

    @property
    def saved_executions(self) -> int:
        return sum(s.saved_executions for s in self.shared)

    def levels(self) -> tuple[tuple[str, ...], ...]:
        """Node ids grouped into dependency levels; everything in one level may run together.

        This is what makes the plan concurrent rather than merely ordered: the executor takes a
        level at a time, so independent capabilities genuinely overlap instead of queueing behind
        one another in topological order.
        """
        depth: dict[str, int] = {}
        for nid in self.dag.order:
            node = self.dag.nodes[nid]
            depth[nid] = 0 if not node.upstream else 1 + max(depth[u] for u in node.upstream)
        buckets: dict[int, list[str]] = {}
        for nid, d in depth.items():
            buckets.setdefault(d, []).append(nid)
        return tuple(tuple(sorted(buckets[d])) for d in sorted(buckets))

    def summary(self) -> dict[str, Any]:
        return {"units": len(self.units), "executable": len(self.executable_units),
                "blocked": len(self.units) - len(self.executable_units),
                "shared_operations": len(self.shared), "saved_executions": self.saved_executions,
                "levels": [list(level) for level in self.levels()]}

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "base": self.base.to_dict(),
                "route_digest": self.route_digest, "environment_digest": self.environment_digest,
                "units": [u.to_dict() for u in self.units],
                "shared": [s.to_dict() for s in self.shared],
                "dag_order": list(self.dag.order), "summary": self.summary()}

    def digest(self) -> str:
        return digest_of(self.to_dict())


def _shared_node_id(operation: str) -> str:
    return f"shared.{operation.replace('_', '-')}"


def _unit_node_id(capability_id: str) -> str:
    return f"unit.{capability_id}"


def plan_execution(
    trace: RouteTrace,
    capabilities: Mapping[str, Capability],
    resolver: EnvironmentResolver,
    *,
    base: ArtifactRef,
    seed: int = 0,
    evaluation_protocol: str | None = None,
) -> ExecutionPlan:
    """Build the shared-work plan for every ``runnable`` entry in ``trace``.

    ``base`` is the model all units start from; its digest is the DAG's external input, so two
    plans over different base models never share a cache entry. ``evaluation_protocol`` is required
    by nodes in the evaluation cache class; passing ``None`` when the route selected a method with a
    ``baseline_eval`` shared operation is an :class:`InvariantViolation`, because an evaluation node
    without a protocol could be silently reused across protocols.
    """
    runnable = [e for e in trace.entries if e.outcome is RouteOutcome.RUNNABLE]
    units: list[WorkUnit] = []
    nodes: list[DagNode] = []
    consumers: dict[str, list[str]] = {}

    # Which shared operations the runnable set actually needs, and who consumes each.
    for entry in runnable:
        cap = capabilities[entry.capability_id]
        for op in cap.shared_operation_ids:
            consumers.setdefault(op, []).append(entry.capability_id)

    needs_protocol = any(SHARED_OPERATION_KINDS.get(op, (None, None))[0] is CacheClass.EVALUATION
                         for op in consumers)
    if needs_protocol and not evaluation_protocol:
        raise InvariantViolation(
            "the selected methods share an evaluation operation, so an evaluation_protocol is "
            "required; without one an evaluation result could be reused across protocols")

    for op in sorted(consumers):
        if op not in SHARED_OPERATION_KINDS:
            raise InvariantViolation(
                f"shared operation {op!r} has no declared cache class; add it to "
                f"SHARED_OPERATION_KINDS so its reuse rules are explicit")
        cache_class, kind = SHARED_OPERATION_KINDS[op]
        nodes.append(DagNode(
            node_id=_shared_node_id(op), operation=op, cache_class=cache_class,
            outputs=(OutputSpec(name="result", kind=kind),), inputs=(base,),
            determinism=Determinism.DETERMINISTIC, seed=seed,
            evaluation_protocol=evaluation_protocol if cache_class is CacheClass.EVALUATION else None,
        ))

    for entry in runnable:
        cap = capabilities[entry.capability_id]
        dispatch = dispatch_for(cap)
        resolution = resolver.resolve(cap)
        upstream = tuple(_shared_node_id(op) for op in sorted(cap.shared_operation_ids))

        state = UnitState.EXECUTABLE
        blocked_by = ""
        detail = dispatch.detail
        if not dispatch.dispatchable:
            state = UnitState.BLOCKED
            blocked_by = dispatch.refusal.value if dispatch.refusal else "no_worker_package"
            detail = dispatch.detail
        elif not resolution.resolved:
            state = UnitState.BLOCKED
            blocked_by = resolution.reason.value
            detail = resolution.detail

        units.append(WorkUnit(
            capability_id=cap.capability_id, implementation_id=cap.implementation_id,
            node_id=_unit_node_id(cap.capability_id), state=state, dispatch=dispatch,
            resolution=resolution, shared_operation_ids=tuple(sorted(cap.shared_operation_ids)),
            blocked_by=blocked_by, detail=detail))

        nodes.append(DagNode(
            node_id=_unit_node_id(cap.capability_id), operation="run_capability",
            cache_class=CacheClass.MODEL_ARTIFACT,
            outputs=(OutputSpec(name="candidate", kind="model"),), inputs=(base,),
            upstream=upstream, implementation=cap.implementation_id,
            runtime=resolution.environment_id, determinism=Determinism.DETERMINISTIC, seed=seed,
            config={"capability_id": cap.capability_id,
                    "algorithm_family": cap.algorithm_family,
                    "providers": sorted(cap.provider_repo_ids)},
        ))

    dag = Dag(nodes)
    shared = tuple(
        SharedNode(node_id=_shared_node_id(op), operation=op,
                   consumers=tuple(sorted(set(consumers[op]))),
                   semantic_key=dag.keys[_shared_node_id(op)])
        for op in sorted(consumers))

    return ExecutionPlan(base=base, units=tuple(units), shared=shared, dag=dag,
                         route_digest=trace.digest(), environment_digest=resolver.digest())


# --------------------------------------------------------------------------- execution

@runtime_checkable
class NodeRunnerPort(Protocol):
    """Runs one planned node. Injected, so the executor itself owns no policy and no vendor code.

    The implementations that matter are the existing application services —
    ``GenerateCandidate`` for a training unit, ``SelectFusion`` for a merge unit. They already hold
    the ordering that must not be re-derived: split-leakage check, archive-only and licence gates,
    base-digest verification, resource admission, then the worker, then the base digest re-verified
    and the result rejected if it moved. Re-implementing any of that here would create a second
    policy path, and the second path is where a hole eventually appears.
    """

    def run_node(self, node_id: str, plan: "ExecutionPlan") -> "NodeResult": ...


@dataclass(frozen=True)
class NodeResult:
    node_id: str
    reason_code: ReasonCode
    seconds: float = 0.0
    detail: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.reason_code is ReasonCode.OK

    def to_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "reason_code": self.reason_code.value,
                "seconds": round(self.seconds, 3), "detail": self.detail[:2000],
                "data": dict(self.data)}


@dataclass(frozen=True)
class ExecutionReport:
    plan_digest: str
    results: tuple[NodeResult, ...]
    skipped: tuple[tuple[str, str], ...]
    wall_seconds: float
    max_concurrency: int

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results) and not self.skipped

    def to_dict(self) -> dict[str, Any]:
        return {"plan_digest": self.plan_digest, "max_concurrency": self.max_concurrency,
                "wall_seconds": round(self.wall_seconds, 3),
                "results": [r.to_dict() for r in self.results],
                "skipped": [{"node_id": n, "reason": r} for n, r in self.skipped],
                "summary": {"nodes": len(self.results), "failed": sum(1 for r in self.results if not r.ok),
                            "skipped": len(self.skipped)}}


class CoExecutor:
    """Runs a plan level by level, with the nodes inside a level overlapping.

    Concurrency is bounded by ``max_concurrency`` and is safe to raise because every unit is a
    subprocess under the S06 supervisor: the GIL is not in the path, and a hung child is torn down
    with its process group rather than leaking device memory.

    Two guarantees a reviewer can check:

    * **A shared node runs once.** It sits at a lower level than its consumers, so every consumer
      sees the same result. If a shared node fails, its consumers are *skipped with that reason*,
      never retried individually against a half-built input.
    * **Order within a level does not change the outcome.** Nodes in one level have no edge between
      them by construction, so results are reported sorted by ``node_id`` regardless of completion
      order, keeping the report deterministic even though execution is not ordered.
    """

    def __init__(self, runner: NodeRunnerPort, *, max_concurrency: int = 2) -> None:
        if max_concurrency < 1:
            raise InvariantViolation("max_concurrency must be at least 1")
        self.runner = runner
        self.max_concurrency = int(max_concurrency)

    def execute(self, plan: ExecutionPlan) -> ExecutionReport:
        import concurrent.futures
        import time

        blocked = {u.node_id: f"{u.blocked_by}: {u.detail}" for u in plan.units if not u.executable}
        failed_nodes: dict[str, str] = {}
        results: list[NodeResult] = []
        skipped: list[tuple[str, str]] = list(blocked.items())
        started = time.monotonic()

        for level in plan.levels():
            ready: list[str] = []
            for node_id in level:
                if node_id in blocked:
                    continue
                upstream = plan.dag.nodes[node_id].upstream
                broken = [u for u in upstream if u in failed_nodes or u in blocked]
                if broken:
                    reason = f"upstream {broken[0]} did not produce a result"
                    skipped.append((node_id, reason))
                    failed_nodes[node_id] = reason
                    continue
                ready.append(node_id)
            if not ready:
                continue
            width = min(self.max_concurrency, len(ready))
            with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
                futures = {pool.submit(self._run_one, node_id, plan): node_id for node_id in ready}
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    results.append(result)
                    if not result.ok:
                        failed_nodes[result.node_id] = result.reason_code.value

        results.sort(key=lambda r: r.node_id)
        skipped.sort()
        return ExecutionReport(plan_digest=plan.digest(), results=tuple(results),
                               skipped=tuple(skipped),
                               wall_seconds=time.monotonic() - started,
                               max_concurrency=self.max_concurrency)

    def _run_one(self, node_id: str, plan: ExecutionPlan) -> NodeResult:
        import time

        started = time.monotonic()
        try:
            result = self.runner.run_node(node_id, plan)
        except Exception as exc:  # noqa: BLE001 - one node's crash must not lose the other results
            return NodeResult(node_id, ReasonCode.FAILED_TEST,
                              seconds=time.monotonic() - started,
                              detail=f"{type(exc).__name__}: {exc}")
        if result.seconds:
            return result
        return NodeResult(result.node_id, result.reason_code, time.monotonic() - started,
                          result.detail, result.data)


__all__ = ["CoExecutor", "ExecutionPlan", "ExecutionReport", "NodeResult", "NodeRunnerPort",
           "SHARED_OPERATION_KINDS", "SharedNode", "UnitState", "WorkUnit", "plan_execution"]
