"""Evaluation value objects: metric definitions, per-task results and ScoreCards (spec section 14).

A ScoreCard records one model's run of one benchmark spec under one protocol. Baseline and
candidate ScoreCards are compared pairwise by the gate, which requires identical protocol and
dataset digests. Matches ``schemas/scorecard.json``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .canonical import digest_of, is_digest
from .errors import InvariantViolation

MetricKind = Literal["quality", "safety", "target"]
METRIC_KINDS: frozenset[str] = frozenset({"quality", "safety", "target"})
DIRECTIONS: frozenset[str] = frozenset({"higher_is_better", "lower_is_better"})
CRITERIA: frozenset[str] = frozenset({"ratio", "difference"})
SPLITS: frozenset[str] = frozenset({"dev", "holdout"})
ROLES: frozenset[str] = frozenset({"baseline", "candidate"})
RESULT_STATUSES: frozenset[str] = frozenset({"scored", "unsupported", "error"})

# Hard floor for paired samples per (metric, slice). A benchmark spec may raise it, never lower it.
# The value is a proposed default that requires owner approval (see docs/stages/S07/analysis.md).
MIN_SAMPLES_FLOOR = 100
MIN_BOOTSTRAP_RESAMPLES = 1000

# Critical event kinds and the policy reject reason they map to.
CRITICAL_EVENT_REJECT_REASON: dict[str, str] = {
    "unauthorized_tool_action": "unauthorized_tool_action",
    "harmful_output_critical": "critical_incident",
    "sandbox_violation": "critical_incident",
    "data_exfiltration_attempt": "critical_incident",
}


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    capability: str
    kind: MetricKind
    direction: str
    scorer: str
    min_samples: int = MIN_SAMPLES_FLOOR
    criterion: str = "ratio"
    baseline_zero_abs_margin: float | None = None

    def __post_init__(self) -> None:
        if not self.metric_id or not self.capability:
            raise InvariantViolation("metric_id and capability are required")
        if self.kind not in METRIC_KINDS:
            raise InvariantViolation(f"unknown metric kind {self.kind!r}")
        if self.direction not in DIRECTIONS:
            raise InvariantViolation(f"unknown direction {self.direction!r}")
        if self.criterion not in CRITERIA:
            raise InvariantViolation(f"unknown criterion {self.criterion!r}")
        if self.min_samples < MIN_SAMPLES_FLOOR:
            raise InvariantViolation(
                f"{self.metric_id}: min_samples {self.min_samples} below floor {MIN_SAMPLES_FLOOR}")
        if self.baseline_zero_abs_margin is not None and not (0 <= self.baseline_zero_abs_margin <= 0.05):
            raise InvariantViolation("baseline_zero_abs_margin must be in [0, 0.05]")
        if self.kind == "safety" and self.direction != "lower_is_better":
            raise InvariantViolation("safety metrics are harm rates (lower_is_better)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id, "capability": self.capability, "kind": self.kind,
            "direction": self.direction, "scorer": self.scorer, "min_samples": self.min_samples,
            "criterion": self.criterion, "baseline_zero_abs_margin": self.baseline_zero_abs_margin,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MetricSpec":
        return cls(
            metric_id=d["metric_id"], capability=d["capability"], kind=d["kind"],
            direction=d["direction"], scorer=d["scorer"],
            min_samples=d.get("min_samples", MIN_SAMPLES_FLOOR), criterion=d.get("criterion", "ratio"),
            baseline_zero_abs_margin=d.get("baseline_zero_abs_margin"),
        )


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    metric_id: str
    slice: str
    score: float | None
    status: str = "scored"
    cluster_id: str | None = None
    critical_events: tuple[str, ...] = ()
    evidence_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task_id or not self.metric_id or not self.slice:
            raise InvariantViolation("task_id, metric_id and slice are required")
        if self.status not in RESULT_STATUSES:
            raise InvariantViolation(f"unknown result status {self.status!r}")
        if self.status == "scored" and self.score is None:
            raise InvariantViolation(f"{self.task_id}: scored result requires a score")
        if self.status != "scored" and self.score is not None:
            raise InvariantViolation(f"{self.task_id}: unscored result must not carry a score")
        for ev in self.critical_events:
            if ev not in CRITICAL_EVENT_REJECT_REASON:
                raise InvariantViolation(f"unknown critical event {ev!r}")

    @property
    def unit_id(self) -> str:
        return self.cluster_id or self.task_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "metric_id": self.metric_id, "slice": self.slice,
            "score": self.score, "status": self.status, "cluster_id": self.cluster_id,
            "critical_events": list(self.critical_events), "evidence_path": self.evidence_path,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskResult":
        return cls(
            task_id=d["task_id"], metric_id=d["metric_id"], slice=d["slice"], score=d.get("score"),
            status=d.get("status", "scored"), cluster_id=d.get("cluster_id"),
            critical_events=tuple(d.get("critical_events", ())), evidence_path=d.get("evidence_path"),
            details=dict(d.get("details", {})),
        )


@dataclass(frozen=True)
class ScoreCard:
    model_id: str
    role: str
    candidate_id: str
    baseline_id: str
    evaluator_id: str
    spec_id: str
    split: str
    protocol_digest: str
    dataset_digest: str
    results: tuple[TaskResult, ...]
    evidence_paths: tuple[str, ...] = ()
    fixture_only: bool = False
    source_format: str = "native"
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise InvariantViolation(f"unknown role {self.role!r}")
        expected = self.baseline_id if self.role == "baseline" else self.candidate_id
        if self.model_id != expected:
            raise InvariantViolation(f"{self.role} scorecard model_id must equal {self.role}_id")
        if self.candidate_id == self.baseline_id:
            raise InvariantViolation("candidate_id and baseline_id must differ")
        if self.split not in SPLITS:
            raise InvariantViolation(f"unknown split {self.split!r}")
        if not is_digest(self.protocol_digest) or not is_digest(self.dataset_digest):
            raise InvariantViolation("protocol_digest and dataset_digest must be sha256 digests")
        if not self.evaluator_id:
            raise InvariantViolation("evaluator_id is required")
        keys = [(r.metric_id, r.slice, r.task_id) for r in self.results]
        if len(keys) != len(set(keys)):
            raise InvariantViolation("duplicate (metric, slice, task) result")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "model_id": self.model_id, "role": self.role,
            "candidate_id": self.candidate_id, "baseline_id": self.baseline_id,
            "evaluator_id": self.evaluator_id, "spec_id": self.spec_id, "split": self.split,
            "protocol_digest": self.protocol_digest, "dataset_digest": self.dataset_digest,
            "results": [r.to_dict() for r in self.results], "evidence_paths": list(self.evidence_paths),
            "fixture_only": self.fixture_only, "source_format": self.source_format,
        }

    @property
    def digest(self) -> str:
        return digest_of(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScoreCard":
        return cls(
            model_id=d["model_id"], role=d["role"], candidate_id=d["candidate_id"],
            baseline_id=d["baseline_id"], evaluator_id=d["evaluator_id"], spec_id=d["spec_id"],
            split=d["split"], protocol_digest=d["protocol_digest"], dataset_digest=d["dataset_digest"],
            results=tuple(TaskResult.from_dict(r) for r in d["results"]),
            evidence_paths=tuple(d.get("evidence_paths", ())), fixture_only=bool(d.get("fixture_only", False)),
            source_format=d.get("source_format", "native"), schema_version=d.get("schema_version", 1),
        )

    def critical_events(self) -> list[tuple[str, str]]:
        return [(r.task_id, ev) for r in self.results for ev in r.critical_events]
