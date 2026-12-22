"""PromoteCandidate application service (spec sections 08, 13).

Re-verifies the candidate's CAS bytes, then performs the registry compare-and-swap that
requires an approved Approval with gates_passed evidence. Manual promotion only (ADR-007):
this service never creates approvals itself.
"""

from __future__ import annotations

from ..domain.model_artifact import IntegrityError
from ..domain.registry import DEFAULT_POINTER, Promotion
from ..ports.artifact import ArtifactStorePort
from ..ports.registry_store import RegistryStorePort


def verify_or_record(store: ArtifactStorePort, registry: RegistryStorePort, artifact_id: str, actor: str) -> None:
    artifact = registry.get_artifact(artifact_id)
    try:
        store.verify(artifact.digest)
    except IntegrityError as exc:
        registry.record_integrity_failure(artifact.digest, actor=actor, detail=str(exc))
        raise


class PromoteCandidate:
    """Also satisfies ``ports.RegistryPort.promote(candidate_id, expected_generation, approval_id) -> str``."""

    def __init__(self, store: ArtifactStorePort, registry: RegistryStorePort, *, actor: str,
                 pointer: str = DEFAULT_POINTER) -> None:
        self.store = store
        self.registry = registry
        self.actor = actor
        self.pointer = pointer

    def execute(self, candidate_id: str, expected_generation: int, approval_id: str, *,
                evidence_ref: str | None = None, trial_id: str | None = None, pointer: str | None = None) -> Promotion:
        verify_or_record(self.store, self.registry, candidate_id, self.actor)
        return self.registry.promote(pointer or self.pointer, candidate_id, expected_generation, approval_id,
                                     actor=self.actor, evidence_ref=evidence_ref, trial_id=trial_id)

    def promote(self, candidate_id: str, expected_generation: int, approval_id: str) -> str:
        return self.execute(candidate_id, expected_generation, approval_id).promotion_id
