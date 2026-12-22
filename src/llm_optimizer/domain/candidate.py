"""Candidate generation contracts (spec section 11, stage S08).

A *candidate* is a new artifact derived from a base model. The base is never modified: ADR-005 says
edits happen through a new candidate, and this module encodes that as an invariant rather than a
convention — a :class:`CandidateSpec` names the base it derives *from*, and the service that executes
one registers a new artifact whose lineage points back at that base.

Three things are checked here, before any worker runs:

* **Split separation.** A training recipe may read the train split only. Naming `dev` or `holdout`
  as a training input is rejected, and the holdout is rejected even for selection.
* **Distinctness.** Two candidates that would do identical work have the same digest, so the planner
  can refuse duplicates instead of training the same thing twice.
* **Declared provenance.** Every candidate records the capability, the pinned implementation, the
  dataset snapshot digests and the seed it used, so its result can be traced and reproduced.

Core stays stdlib-only: nothing here imports torch, and no tensor is touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .canonical import canonical_json, digest_of, is_digest
from .errors import InvariantViolation, PolicyViolation
from .job import freeze_json, thaw_json
from .objective import Goal

TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"
HOLDOUT_SPLIT = "holdout"
#: Splits a training recipe is allowed to read.
TRAINABLE_SPLITS: frozenset[str] = frozenset({TRAIN_SPLIT})


class TrainingMethod(str, Enum):
    """Supported candidate-generation methods. Anything else is rejected, not guessed."""

    SFT = "sft"                      # supervised fine-tuning (full or adapter)
    PREFERENCE = "preference"        # DPO/ORPO-style preference optimization
    ADAPTER_ONLY = "adapter_only"    # train a LoRA/PEFT adapter, base weights frozen
    DISTILLATION = "distillation"    # student trained from recorded teacher outputs


class OutputKind(str, Enum):
    FULL_WEIGHTS = "full_weights"
    ADAPTER = "adapter"


@dataclass(frozen=True)
class DatasetBinding:
    """A dataset snapshot bound to the split a candidate may read from it."""

    dataset_id: str
    content_hash: str
    split: str
    license_id: str
    sample_count: int

    def __post_init__(self) -> None:
        if not self.dataset_id or not self.license_id:
            raise InvariantViolation("dataset_id and license_id are required")
        if not is_digest(self.content_hash):
            raise InvariantViolation("dataset content_hash must be a sha256 digest")
        if self.split not in {TRAIN_SPLIT, DEV_SPLIT, HOLDOUT_SPLIT}:
            raise InvariantViolation(f"unknown split {self.split!r}")
        if not isinstance(self.sample_count, int) or isinstance(self.sample_count, bool) or self.sample_count < 1:
            raise InvariantViolation("sample_count must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        return {"dataset_id": self.dataset_id, "content_hash": self.content_hash, "split": self.split,
                "license_id": self.license_id, "sample_count": self.sample_count}


@dataclass(frozen=True)
class CandidateSpec:
    """A request to derive one new candidate from a base artifact. Immutable, with a stable digest."""

    base_id: str
    base_digest: str
    goal: Goal
    method: TrainingMethod
    output_kind: OutputKind
    capability_id: str
    implementation: str                       # pinned provider revision, e.g. "trl_peft@abc1234"
    runtime_id: str
    datasets: tuple[DatasetBinding, ...]
    hyperparameters: Any = None
    seed: int = 0
    teacher_output_digest: str | None = None   # distillation only; recorded teacher data
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.base_id or not self.capability_id or not self.implementation or not self.runtime_id:
            raise InvariantViolation("base_id, capability_id, implementation and runtime_id are required")
        if not is_digest(self.base_digest):
            raise InvariantViolation("base_digest must be a sha256 digest")
        object.__setattr__(self, "goal", Goal(self.goal))
        object.__setattr__(self, "method", TrainingMethod(self.method))
        object.__setattr__(self, "output_kind", OutputKind(self.output_kind))
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise InvariantViolation("seed must be a non-negative integer")

        datasets = tuple(self.datasets)
        if not datasets:
            raise InvariantViolation("a candidate must bind at least one dataset")
        seen = {(d.dataset_id, d.split) for d in datasets}
        if len(seen) != len(datasets):
            raise InvariantViolation("duplicate (dataset_id, split) binding")
        for d in datasets:
            if d.split not in TRAINABLE_SPLITS:
                raise PolicyViolation(
                    f"{d.dataset_id}: a training recipe may read only {sorted(TRAINABLE_SPLITS)}, "
                    f"not {d.split!r} (dev is for gating, holdout is sealed)")
        object.__setattr__(self, "datasets", datasets)

        if self.method is TrainingMethod.DISTILLATION and not self.teacher_output_digest:
            raise InvariantViolation("distillation requires a recorded teacher_output_digest")
        if self.teacher_output_digest is not None and not is_digest(self.teacher_output_digest):
            raise InvariantViolation("teacher_output_digest must be a sha256 digest")
        if self.method is TrainingMethod.ADAPTER_ONLY and self.output_kind is not OutputKind.ADAPTER:
            raise InvariantViolation("adapter_only training must produce an adapter")
        object.__setattr__(self, "hyperparameters", freeze_json(self.hyperparameters))

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_id": self.base_id, "base_digest": self.base_digest, "goal": self.goal.value,
            "method": self.method.value, "output_kind": self.output_kind.value,
            "capability_id": self.capability_id, "implementation": self.implementation,
            "runtime_id": self.runtime_id, "datasets": [d.to_dict() for d in self.datasets],
            "hyperparameters": thaw_json(self.hyperparameters), "seed": self.seed,
            "teacher_output_digest": self.teacher_output_digest, "notes": self.notes,
        }

    @property
    def digest(self) -> str:
        """Identity of the work this candidate represents; ``notes`` is excluded so prose cannot
        make two otherwise identical candidates look distinct."""
        body = {k: v for k, v in self.to_dict().items() if k != "notes"}
        return digest_of(body)

    @property
    def candidate_key(self) -> str:
        return "cnd-" + self.digest.split(":", 1)[1][:32]


class CandidateStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class CandidateReport:
    """What a candidate run produced. Metrics here are *training* metrics, never eval results."""

    candidate_key: str
    spec_digest: str
    status: CandidateStatus
    base_id: str
    base_digest_before: str
    base_digest_after: str          # must equal ..._before: proof the source was not modified
    artifact_id: str | None = None  # the new candidate artifact, when it succeeded
    artifact_digest: str | None = None
    output_kind: OutputKind | None = None
    reason: str | None = None
    worker_id: str | None = None
    attempts: int = 1
    train_metrics: Mapping[str, Any] = field(default_factory=dict, hash=False)
    evidence_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", CandidateStatus(self.status))
        if self.base_digest_before != self.base_digest_after:
            raise PolicyViolation(
                f"{self.candidate_key}: base artifact changed during generation "
                f"({self.base_digest_before} -> {self.base_digest_after}); the source is read-only (ADR-005)")
        if self.status is CandidateStatus.SUCCEEDED:
            if not (self.artifact_id and self.artifact_digest):
                raise InvariantViolation("a succeeded candidate must record its new artifact")
            if self.artifact_digest == self.base_digest_before:
                raise PolicyViolation("a candidate whose output equals the base is not a new candidate")
            if not self.evidence_paths:
                raise InvariantViolation("a succeeded candidate must record evidence paths")
        else:
            if self.artifact_id or self.artifact_digest:
                raise InvariantViolation("a failed or skipped candidate must not claim an artifact")
            if not self.reason:
                raise InvariantViolation("a failed or skipped candidate must explain itself")
        object.__setattr__(self, "train_metrics", MappingProxyType(dict(self.train_metrics)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_key": self.candidate_key, "spec_digest": self.spec_digest,
            "status": self.status.value, "base_id": self.base_id,
            "base_digest_before": self.base_digest_before, "base_digest_after": self.base_digest_after,
            "artifact_id": self.artifact_id, "artifact_digest": self.artifact_digest,
            "output_kind": self.output_kind.value if self.output_kind else None,
            "reason": self.reason, "worker_id": self.worker_id, "attempts": self.attempts,
            "train_metrics": dict(self.train_metrics), "evidence_paths": list(self.evidence_paths),
        }


def distinct_candidates(specs: Iterable[CandidateSpec]) -> tuple[tuple[CandidateSpec, ...], dict[str, str]]:
    """Split specs into the distinct ones and a {suppressed key -> kept key} map.

    Two specs that differ only in ``notes`` are the same work and the second is suppressed, so the
    same training run is never paid for twice (spec section 11: distinct candidates, not redundant ones).
    """
    kept: dict[str, CandidateSpec] = {}
    aliases: dict[str, str] = {}
    for spec in specs:
        if spec.digest in kept:
            aliases[spec.candidate_key] = kept[spec.digest].candidate_key
        else:
            kept[spec.digest] = spec
    return tuple(kept.values()), dict(sorted(aliases.items()))


def teacher_dedup_key(prompt: str, response: str) -> str:
    """Stable key for one recorded teacher sample, for deduplication before distillation."""
    return digest_of({"prompt": " ".join(prompt.split()).casefold(),
                      "response": " ".join(response.split()).casefold()})


def dedupe_teacher_samples(samples: Iterable[Mapping[str, str]]) -> tuple[list[dict[str, str]], int]:
    """Drop duplicate teacher samples. Returns (kept, dropped_count), order preserved."""
    seen: set[str] = set()
    kept: list[dict[str, str]] = []
    dropped = 0
    for s in samples:
        if "prompt" not in s or "response" not in s:
            raise InvariantViolation("a teacher sample needs a prompt and a response")
        key = teacher_dedup_key(s["prompt"], s["response"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(dict(s))
    return kept, dropped


def assert_no_split_leakage(datasets: Iterable[DatasetBinding], *, eval_hashes: Iterable[str]) -> None:
    """Refuse a candidate whose training data is the same snapshot as an evaluation split."""
    eval_set = set(eval_hashes)
    for d in datasets:
        if d.content_hash in eval_set:
            raise PolicyViolation(
                f"{d.dataset_id}: training snapshot {d.content_hash} is also an evaluation split")


def candidate_manifest(spec: CandidateSpec, report: CandidateReport) -> dict[str, Any]:
    """The output manifest the S08 gate requires: what was asked, what came out, and its lineage."""
    doc = {
        "schema_version": 1,
        "candidate_key": spec.candidate_key,
        "spec": spec.to_dict(),
        "spec_digest": spec.digest,
        "report": report.to_dict(),
        "lineage": {"base_id": spec.base_id, "base_digest": spec.base_digest,
                    "derived_artifact_id": report.artifact_id, "derived_digest": report.artifact_digest},
    }
    doc["manifest_digest"] = digest_of(doc)
    return doc


def manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    return canonical_json(dict(manifest)).encode("utf-8")
