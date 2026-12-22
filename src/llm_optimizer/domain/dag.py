"""Immutable computation DAG (spec section 10, stage S05).

Nodes are frozen, carry explicit input ``ArtifactRef``s and ordered upstream node ids, and declare
typed outputs. ``Dag`` validates (duplicate ids, unknown dependencies, cycles with the offending
path), computes a deterministic topological order (Kahn's algorithm, lexicographic tie-break) and
semantic keys, and structurally deduplicates nodes whose semantic keys are identical so a shared
ancestor executes once. There is no implicit mutable global model: every dependency is explicit.

Semantic key of a node: ``inputs`` is the ordered list of its external ``ArtifactRef`` digests
followed by the semantic keys of its upstream nodes, in declared order. Upstream output digests
are unknown at plan time; for reusable (deterministic or seed-fixed) operations the upstream
semantic key determines the upstream output, so it is the plan-time identity of that input.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .artifacts import ARTIFACT_KINDS, ArtifactRef
from .errors import InvariantViolation
from .job import (
    CacheClass,
    CacheScope,
    Determinism,
    ReusePolicy,
    SemanticKeyFields,
    freeze_json,
    reuse_decision,
    thaw_json,
)

NODE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.:@-]*$")
OPERATION_RE = re.compile(r"^[a-z][a-z0-9_.]*$")  # same pattern as schemas/job.json "operation"
OUTPUT_KINDS: frozenset[str] = ARTIFACT_KINDS | frozenset({"scorecard", "preflight"})


class DagValidationError(InvariantViolation):
    pass


@dataclass(frozen=True)
class OutputSpec:
    name: str
    kind: str

    def __post_init__(self) -> None:
        if not self.name or not NODE_ID_RE.match(self.name):
            raise InvariantViolation(f"invalid output name {self.name!r}")
        if self.kind not in OUTPUT_KINDS:
            raise InvariantViolation(f"unknown output kind {self.kind!r}")

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "kind": self.kind}


@dataclass(frozen=True)
class DagNode:
    node_id: str
    operation: str
    cache_class: CacheClass
    outputs: tuple[OutputSpec, ...]
    inputs: tuple[ArtifactRef, ...] = ()
    upstream: tuple[str, ...] = ()
    implementation: str | None = None
    runtime: str | None = None
    config: Any = None
    schema: int | None = 1
    seed: int | None = None
    policy: str | None = None
    evaluation_protocol: str | None = None
    authorization_scope: str | None = None
    hardware_semantics: Any = None
    determinism: Determinism = Determinism.DETERMINISTIC
    reuse_policy: ReusePolicy = field(default_factory=ReusePolicy)
    scope: CacheScope = CacheScope.OPTIMIZER

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not NODE_ID_RE.match(self.node_id):
            raise InvariantViolation(f"invalid node id {self.node_id!r}")
        if not isinstance(self.operation, str) or not OPERATION_RE.match(self.operation):
            raise InvariantViolation(f"invalid operation {self.operation!r}")
        object.__setattr__(self, "cache_class", CacheClass(self.cache_class))
        object.__setattr__(self, "determinism", Determinism(self.determinism))
        object.__setattr__(self, "scope", CacheScope(self.scope))
        outputs = tuple(self.outputs)
        if not outputs:
            raise InvariantViolation(f"node {self.node_id}: at least one typed output is required")
        names = [o.name for o in outputs]
        if len(set(names)) != len(names):
            raise InvariantViolation(f"node {self.node_id}: duplicate output names")
        object.__setattr__(self, "outputs", outputs)
        inputs = tuple(self.inputs)
        for ref in inputs:
            if not isinstance(ref, ArtifactRef):
                raise InvariantViolation(f"node {self.node_id}: inputs must be ArtifactRef")
        object.__setattr__(self, "inputs", inputs)
        upstream = tuple(self.upstream)
        if self.node_id in upstream:
            raise DagValidationError(f"node {self.node_id} depends on itself")
        object.__setattr__(self, "upstream", upstream)
        object.__setattr__(self, "config", freeze_json(self.config))
        object.__setattr__(self, "hardware_semantics", freeze_json(self.hardware_semantics))
        if self.cache_class is CacheClass.EVALUATION and self.evaluation_protocol is None:
            raise InvariantViolation(f"node {self.node_id}: evaluation nodes require an evaluation_protocol")
        # Validate the key fields eagerly so a malformed node fails at construction.
        self.key_fields(())

    @property
    def reusable(self) -> bool:
        return reuse_decision(self.determinism, self.seed, self.reuse_policy)[0]

    @property
    def reuse_reason(self) -> str:
        return reuse_decision(self.determinism, self.seed, self.reuse_policy)[1]

    def key_fields(self, upstream_keys: Iterable[str]) -> SemanticKeyFields:
        return SemanticKeyFields(
            operation=self.operation,
            implementation=self.implementation,
            runtime=self.runtime,
            inputs=tuple(r.digest for r in self.inputs) + tuple(upstream_keys),
            config=thaw_json(self.config),
            schema=self.schema,
            seed=self.seed,
            policy=self.policy,
            evaluation_protocol=self.evaluation_protocol,
            authorization_scope=self.authorization_scope,
            hardware_semantics=thaw_json(self.hardware_semantics),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "operation": self.operation,
            "cache_class": self.cache_class.value,
            "outputs": [o.to_dict() for o in self.outputs],
            "inputs": [r.to_dict() for r in self.inputs],
            "upstream": list(self.upstream),
            "implementation": self.implementation,
            "runtime": self.runtime,
            "config": thaw_json(self.config),
            "schema": self.schema,
            "seed": self.seed,
            "policy": self.policy,
            "evaluation_protocol": self.evaluation_protocol,
            "authorization_scope": self.authorization_scope,
            "hardware_semantics": thaw_json(self.hardware_semantics),
            "determinism": self.determinism.value,
            "reuse_policy": self.reuse_policy.to_dict(),
            "scope": self.scope.value,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DagNode":
        return cls(
            node_id=d["node_id"],
            operation=d["operation"],
            cache_class=CacheClass(d["cache_class"]),
            outputs=tuple(OutputSpec(**o) for o in d["outputs"]),
            inputs=tuple(ArtifactRef.from_dict(r) for r in d["inputs"]),
            upstream=tuple(d["upstream"]),
            implementation=d["implementation"],
            runtime=d["runtime"],
            config=d["config"],
            schema=d["schema"],
            seed=d["seed"],
            policy=d["policy"],
            evaluation_protocol=d["evaluation_protocol"],
            authorization_scope=d["authorization_scope"],
            hardware_semantics=d["hardware_semantics"],
            determinism=Determinism(d["determinism"]),
            reuse_policy=ReusePolicy(**d["reuse_policy"]),
            scope=CacheScope(d["scope"]),
        )


@dataclass(frozen=True)
class DedupResult:
    dag: "Dag"
    aliases: Mapping[str, str]  # suppressed node id -> canonical node id
    requested_nodes: int
    unique_nodes: int


def _find_cycle(nodes: Mapping[str, DagNode], remaining: set[str]) -> list[str]:
    """Return a cycle path ``[a, b, ..., a]`` among ``remaining`` (deterministic)."""
    color: dict[str, int] = {}
    stack: list[str] = []

    def dfs(n: str) -> list[str] | None:
        color[n] = 1
        stack.append(n)
        for u in sorted(set(nodes[n].upstream)):
            if u not in remaining:
                continue
            if color.get(u) == 1:
                return stack[stack.index(u):] + [u]
            if color.get(u) is None:
                found = dfs(u)
                if found:
                    return found
        stack.pop()
        color[n] = 2
        return None

    for start in sorted(remaining):
        if color.get(start) is None:
            found = dfs(start)
            if found:
                # edges point upstream; report in execution (dependency -> dependent) direction
                return list(reversed(found))
    return sorted(remaining)  # unreachable for a genuine cycle


class Dag:
    """Validated, immutable computation DAG."""

    def __init__(self, nodes: Iterable[DagNode]) -> None:
        by_id: dict[str, DagNode] = {}
        for n in nodes:
            if not isinstance(n, DagNode):
                raise DagValidationError("Dag accepts DagNode instances only")
            if n.node_id in by_id:
                raise DagValidationError(f"duplicate node id {n.node_id!r}")
            by_id[n.node_id] = n
        for n in sorted(by_id.values(), key=lambda x: x.node_id):
            unknown = [u for u in n.upstream if u not in by_id]
            if unknown:
                raise DagValidationError(f"node {n.node_id!r} depends on unknown node(s) {sorted(set(unknown))}")
        self._nodes: Mapping[str, DagNode] = MappingProxyType(by_id)
        self._order: tuple[str, ...] = self._topological_order()
        keys: dict[str, str] = {}
        for nid in self._order:
            n = by_id[nid]
            keys[nid] = n.key_fields(keys[u] for u in n.upstream).key()
        self._keys: Mapping[str, str] = MappingProxyType(keys)

    def _topological_order(self) -> tuple[str, ...]:
        indegree = {nid: len(set(n.upstream)) for nid, n in self._nodes.items()}
        dependents: dict[str, list[str]] = {nid: [] for nid in self._nodes}
        for nid, n in self._nodes.items():
            for u in set(n.upstream):
                dependents[u].append(nid)
        ready = [nid for nid, d in indegree.items() if d == 0]
        heapq.heapify(ready)
        order: list[str] = []
        while ready:
            nid = heapq.heappop(ready)
            order.append(nid)
            for dep in dependents[nid]:
                indegree[dep] -= 1
                if indegree[dep] == 0:
                    heapq.heappush(ready, dep)
        if len(order) != len(self._nodes):
            remaining = set(self._nodes) - set(order)
            path = _find_cycle(self._nodes, remaining)
            raise DagValidationError("cycle detected: " + " -> ".join(path))
        return tuple(order)

    # ------------------------------------------------------------------ accessors
    @property
    def nodes(self) -> Mapping[str, DagNode]:
        return self._nodes

    @property
    def order(self) -> tuple[str, ...]:
        return self._order

    @property
    def keys(self) -> Mapping[str, str]:
        return self._keys

    def semantic_key(self, node_id: str) -> str:
        return self._keys[node_id]

    def __len__(self) -> int:
        return len(self._nodes)

    def __iter__(self):
        return (self._nodes[nid] for nid in self._order)

    # ------------------------------------------------------------------ dedup
    def dedup(self) -> DedupResult:
        """Collapse reusable nodes with identical semantic keys onto the lexicographically smallest
        node id. Non-reusable (stochastic without reuse policy/fixed seed) nodes are never merged."""
        groups: dict[str, list[str]] = {}
        for nid in self._order:
            if self._nodes[nid].reusable:
                groups.setdefault(self._keys[nid], []).append(nid)
        aliases: dict[str, str] = {}
        for ids in groups.values():
            canonical = min(ids)
            for nid in ids:
                if nid != canonical:
                    aliases[nid] = canonical
        new_nodes = []
        for nid in self._order:
            if nid in aliases:
                continue
            n = self._nodes[nid]
            new_upstream = tuple(aliases.get(u, u) for u in n.upstream)
            new_nodes.append(n if new_upstream == n.upstream else replace(n, upstream=new_upstream))
        deduped = Dag(new_nodes)
        for nid in deduped.order:  # keys are invariant under aliasing (they use upstream keys)
            if deduped.keys[nid] != self._keys[nid]:
                raise InvariantViolation(f"semantic key changed during dedup for {nid}")
        return DedupResult(dag=deduped, aliases=MappingProxyType(dict(sorted(aliases.items()))),
                           requested_nodes=len(self), unique_nodes=len(deduped))
