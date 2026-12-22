"""RestoreVersion application service (spec section 08): reverify selected artifact + swap pointer.

Restore never deletes anything: it moves the active pointer back to a previously active,
re-verified artifact under a new generation (compare-and-swap on expected_generation).
"""

from __future__ import annotations

from ..domain.registry import DEFAULT_POINTER, NotFoundError, Promotion
from ..ports.artifact import ArtifactStorePort
from ..ports.registry_store import RegistryStorePort
from .promote import verify_or_record


class RestoreVersion:
    def __init__(self, store: ArtifactStorePort, registry: RegistryStorePort, *, actor: str,
                 pointer: str = DEFAULT_POINTER) -> None:
        self.store = store
        self.registry = registry
        self.actor = actor
        self.pointer = pointer

    def execute(self, target_id: str, expected_generation: int, *, reason: str, pointer: str | None = None) -> Promotion:
        verify_or_record(self.store, self.registry, target_id, self.actor)
        return self.registry.restore(pointer or self.pointer, target_id, expected_generation, actor=self.actor,
                                     reason=reason)

    def restore_previous(self, *, reason: str, pointer: str | None = None) -> Promotion:
        """Roll back to the artifact that was active before the current one."""
        name = pointer or self.pointer
        current = self.registry.active_pointer(name)
        if current is None:
            raise NotFoundError(f"pointer {name!r} is not set")
        last = self.registry.pointer_history(name)[-1]
        if last.previous_artifact_id is None:
            raise NotFoundError(f"pointer {name!r} has no previous artifact")
        return self.execute(last.previous_artifact_id, current.generation, reason=reason, pointer=name)
