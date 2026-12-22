"""GenerateCandidate: orchestrate one candidate training run (spec section 11, stage S08).

The service owns the *decisions*; a worker owns the computation. Everything that could go wrong for
policy reasons is settled before a worker is started, in this order:

1. the base artifact exists, and its CAS bytes verify;
2. the capability is executable — an ``archive_only`` provider is refused outright;
3. the capability's licence decision is approved, and every dataset's licence is approved;
4. the recipe reads the train split only, and no training snapshot is an evaluation split;
5. resources are admitted by the S06 scheduler, which also means the estimate is known.

Only then does the worker run. Afterwards the base artifact is **re-verified**: if its digest moved,
the run is rejected as a source overwrite even if the worker reported success (ADR-005).

The worker is injected as a port, so a fake worker drives the whole flow on a machine with no GPU,
and the real trl/peft/unsloth workers run out-of-process on a machine that has one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, runtime_checkable

from ..domain.artifacts import ArtifactRef
from ..domain.candidate import (
    CandidateReport,
    CandidateSpec,
    CandidateStatus,
    OutputKind,
    assert_no_split_leakage,
    candidate_manifest,
)
from ..domain.capability import Capability, ExecutionStatus
from ..domain.errors import PolicyViolation, ReasonCode, is_retryable
from ..domain.license import LicenseDecision, evaluate_license_gate
from ..domain.model_artifact import IntegrityError
from ..domain.resources import EstimateSource, ResourceRequest, WorkloadClass
from ..ports.artifact import ArtifactStorePort
from ..ports.registry_store import RegistryStorePort


@runtime_checkable
class CandidateWorkerPort(Protocol):
    """Runs one candidate. Implemented out-of-process by ``worker-packages/training``."""

    def train(self, request: "CandidateJobRequest") -> "CandidateJobResult": ...


@dataclass(frozen=True)
class CandidateJobRequest:
    candidate_key: str
    spec: CandidateSpec
    base_path: Path          # read-only mount of the base artifact's CAS data
    output_dir: Path         # where the worker writes its result
    attempt: int = 1
    timeout_seconds: int = 3600

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_key": self.candidate_key, "spec_digest": self.spec.digest,
                "base_path": str(self.base_path), "output_dir": str(self.output_dir),
                "attempt": self.attempt, "timeout_seconds": self.timeout_seconds}


@dataclass(frozen=True)
class CandidateJobResult:
    reason_code: ReasonCode
    output_path: Path | None = None
    train_metrics: Mapping[str, Any] | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.reason_code is ReasonCode.OK and self.output_path is None:
            raise PolicyViolation("a successful candidate run must produce an output path")
        if self.reason_code is not ReasonCode.OK and self.output_path is not None:
            raise PolicyViolation("a failed candidate run must not present an output")


class CandidateRefused(PolicyViolation):
    """The candidate was refused before any worker ran."""


class GenerateCandidate:
    def __init__(self, store: ArtifactStorePort, registry: RegistryStorePort, worker: CandidateWorkerPort, *,
                 scheduler: Any | None = None, actor: str = "system",
                 evidence_root: Path | None = None, max_attempts: int = 2,
                 clock: Callable[[], float] | None = None) -> None:
        self.store = store
        self.registry = registry
        self.worker = worker
        self.scheduler = scheduler
        self.actor = actor
        self.evidence_root = Path(evidence_root) if evidence_root else None
        self.max_attempts = max_attempts
        import time as _t

        self.clock = clock or _t.monotonic

    # ------------------------------------------------------------------ checks
    def _check_capability(self, spec: CandidateSpec, capability: Capability) -> None:
        if capability.capability_id != spec.capability_id:
            raise CandidateRefused("capability does not match the candidate spec")
        if capability.execution_status is ExecutionStatus.ARCHIVE_ONLY_NEVER_EXECUTABLE:
            raise CandidateRefused(
                f"{capability.capability_id}: archive-only providers are preserved as source and are "
                f"never executed (AGENTS.md rule 4)")
        if capability.execution_status is not ExecutionStatus.ENABLED:
            raise CandidateRefused(
                f"{capability.capability_id}: execution_status is {capability.execution_status.value}; "
                f"a capability must be verified and enabled before it can train anything")
        if spec.goal.value not in set(capability.allowed_objectives):
            raise CandidateRefused(
                f"{capability.capability_id} does not serve goal {spec.goal.value!r}")

    def _check_licenses(self, spec: CandidateSpec, decisions: Mapping[str, LicenseDecision]) -> None:
        components = [spec.capability_id] + [d.license_id for d in spec.datasets]
        gate = evaluate_license_gate(components, dict(decisions), purpose="execution")
        if not gate.allowed:
            raise CandidateRefused(
                f"licence not approved for {list(gate.blocked_components)}; nothing may execute "
                f"until an authorised reviewer decides (D-05)")

    def _verify_base(self, spec: CandidateSpec) -> str:
        artifact = self.registry.get_artifact(spec.base_id)
        if artifact.digest != spec.base_digest:
            raise CandidateRefused(
                f"base {spec.base_id} is {artifact.digest}, the spec pins {spec.base_digest}")
        self.store.verify(artifact.digest)  # raises IntegrityError
        return artifact.digest

    def _admit(self, spec: CandidateSpec, estimate: ResourceRequest | None):
        if self.scheduler is None or estimate is None:
            return None
        decision = self.scheduler.admit(estimate, holder=spec.candidate_key)
        if not decision.admitted:
            raise CandidateRefused(f"resources refused: {'; '.join(decision.reasons)}")
        return decision

    # ------------------------------------------------------------------ execute
    def execute(self, spec: CandidateSpec, *, capability: Capability,
                license_decisions: Mapping[str, LicenseDecision],
                output_root: Path, eval_dataset_hashes: Iterable[str] = (),
                resource_estimate: ResourceRequest | None = None,
                timeout_seconds: int = 3600) -> CandidateReport:
        """Run one candidate. Returns a report; raises ``CandidateRefused`` only for policy refusals
        that must not be recorded as an attempt (nothing was run)."""
        assert_no_split_leakage(spec.datasets, eval_hashes=eval_dataset_hashes)
        self._check_capability(spec, capability)
        self._check_licenses(spec, license_decisions)
        before = self._verify_base(spec)

        if resource_estimate is not None and resource_estimate.estimate_source is EstimateSource.UNKNOWN:
            raise CandidateRefused("resource estimate is unknown; admission would be a guess")
        reservation = self._admit(spec, resource_estimate)

        base_path = self.store.object_path(before) / "data"
        output_dir = Path(output_root) / spec.candidate_key
        output_dir.mkdir(parents=True, exist_ok=True)

        attempts = 0
        last: CandidateJobResult | None = None
        try:
            while attempts < self.max_attempts:
                attempts += 1
                request = CandidateJobRequest(candidate_key=spec.candidate_key, spec=spec,
                                              base_path=base_path, output_dir=output_dir,
                                              attempt=attempts, timeout_seconds=timeout_seconds)
                last = self.worker.train(request)
                if last.reason_code is ReasonCode.OK:
                    break
                if not is_retryable(last.reason_code):
                    break
        finally:
            if reservation is not None and self.scheduler is not None:
                self.scheduler.release(reservation.lease_ids)

        assert last is not None
        after = self.registry.get_artifact(spec.base_id).digest
        try:
            self.store.verify(after)
        except IntegrityError as exc:
            return self._failed(spec, before, after, attempts,
                                f"base artifact failed verification after the run: {exc}")

        if last.reason_code is not ReasonCode.OK:
            return self._failed(spec, before, after, attempts,
                                f"{last.reason_code.value}: {last.detail}".rstrip(": "))

        assert last.output_path is not None
        stored = self.store.import_path(last.output_path, "adapter" if spec.output_kind is OutputKind.ADAPTER
                                        else "model")
        if stored.digest == before:
            return self._failed(spec, before, after, attempts,
                                "the worker returned the base unchanged; that is not a candidate")

        artifact, _created = self._register(spec, stored)
        evidence = self._write_evidence(spec, stored.digest, last)
        return CandidateReport(
            candidate_key=spec.candidate_key, spec_digest=spec.digest, status=CandidateStatus.SUCCEEDED,
            base_id=spec.base_id, base_digest_before=before, base_digest_after=after,
            artifact_id=artifact.id, artifact_digest=stored.digest, output_kind=spec.output_kind,
            worker_id=spec.implementation, attempts=attempts,
            train_metrics=dict(last.train_metrics or {}), evidence_paths=evidence)

    def _register(self, spec: CandidateSpec, stored):
        from ..domain.model_artifact import ModelArtifact, artifact_id_for

        artifact = ModelArtifact(
            id=artifact_id_for(stored.digest), digest=stored.digest,
            kind="adapter" if spec.output_kind is OutputKind.ADAPTER else "model",
            name=spec.candidate_key, parent_ids=(spec.base_id,), base_id=spec.base_id,
            size_bytes=stored.manifest.total_size, file_count=len(stored.manifest.files),
            metadata={"goal": spec.goal.value, "method": spec.method.value,
                      "capability_id": spec.capability_id, "implementation": spec.implementation,
                      "seed": spec.seed, "spec_digest": spec.digest})
        return self.registry.register_artifact(artifact, stored.manifest, actor=self.actor)

    def _failed(self, spec: CandidateSpec, before: str, after: str, attempts: int,
                reason: str) -> CandidateReport:
        return CandidateReport(
            candidate_key=spec.candidate_key, spec_digest=spec.digest, status=CandidateStatus.FAILED,
            base_id=spec.base_id, base_digest_before=before, base_digest_after=after,
            reason=reason, worker_id=spec.implementation, attempts=attempts)

    def _write_evidence(self, spec: CandidateSpec, digest: str, result: CandidateJobResult) -> tuple[str, ...]:
        if self.evidence_root is None:
            return (f"candidate/{spec.candidate_key}/manifest.json",)
        from ..domain.canonical import canonical_json

        directory = self.evidence_root / "candidates" / spec.candidate_key
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"candidate_key": spec.candidate_key, "spec": spec.to_dict(),
                   "artifact_digest": digest, "train_metrics": dict(result.train_metrics or {}),
                   "reason_code": result.reason_code.value}
        path = directory / "train_report.json"
        path.write_text(canonical_json(payload) + "\n", encoding="utf-8")
        try:
            rel = path.relative_to(self.evidence_root)
        except ValueError:  # pragma: no cover
            rel = path
        return (str(rel),)

    # ------------------------------------------------------------------ batch
    def execute_all(self, specs: Iterable[CandidateSpec], **kw) -> list[CandidateReport]:
        """Run several candidates; a refusal becomes a SKIPPED report instead of aborting the batch."""
        out: list[CandidateReport] = []
        for spec in specs:
            try:
                out.append(self.execute(spec, **kw))
            except CandidateRefused as exc:
                base = self.registry.get_artifact(spec.base_id).digest
                out.append(CandidateReport(
                    candidate_key=spec.candidate_key, spec_digest=spec.digest,
                    status=CandidateStatus.SKIPPED, base_id=spec.base_id,
                    base_digest_before=base, base_digest_after=base, reason=str(exc),
                    worker_id=spec.implementation, attempts=0))
        return out


def training_report(reports: Iterable[CandidateReport], *, engine: str) -> dict[str, Any]:
    """The per-engine training report the S08 gate asks for."""
    rows = [r.to_dict() for r in reports]
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return {"schema_version": 1, "engine": engine, "counts": counts,
            "candidates": rows,
            "source_overwrites_detected": 0,  # a non-zero value cannot occur: CandidateReport refuses to exist
            "manifests": [candidate_manifest_ref(r) for r in rows]}


def candidate_manifest_ref(row: Mapping[str, Any]) -> dict[str, Any]:
    return {"candidate_key": row["candidate_key"], "spec_digest": row["spec_digest"],
            "artifact_digest": row.get("artifact_digest")}


__all__ = ["CandidateJobRequest", "CandidateJobResult", "CandidateRefused", "CandidateWorkerPort",
           "GenerateCandidate", "candidate_manifest", "training_report"]
