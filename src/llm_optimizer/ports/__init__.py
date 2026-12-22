"""Hexagonal ports (spec section 08). Infrastructure adapters implement these Protocols.

Stage owners extend this package with new modules (e.g. ports/artifact.py); keep
signatures here stable once published.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..domain.artifacts import ArtifactRef, JobResult, JobSpec


@runtime_checkable
class OptimizerPort(Protocol):
    def capabilities(self) -> dict[str, Any]: ...
    def supports(self, job: JobSpec) -> bool: ...
    def estimate(self, job: JobSpec) -> dict[str, Any]: ...
    def run(self, job: JobSpec) -> JobResult: ...


@runtime_checkable
class EvaluatorPort(Protocol):
    def evaluate(self, candidate: ArtifactRef, spec_id: str) -> Any: ...  # returns ScoreCard (S07)


@runtime_checkable
class RegistryPort(Protocol):
    def promote(self, candidate_id: str, expected_generation: int, approval_id: str) -> str: ...
