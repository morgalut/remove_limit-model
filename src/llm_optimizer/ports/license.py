"""License ports (spec section 06). Implemented by infrastructure/security/licenses."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..domain.license import LicenseDecision, ObservedLicense


@runtime_checkable
class LicenseScannerPort(Protocol):
    """Read-only scan. Returns observations, never decisions."""

    def scan(self, root: Path) -> list[ObservedLicense]: ...


@runtime_checkable
class LicenseDecisionStorePort(Protocol):
    def get(self, component: str) -> LicenseDecision | None: ...
    def all(self) -> dict[str, LicenseDecision]: ...


@runtime_checkable
class SbomWriterPort(Protocol):
    def cyclonedx(self, components: list[dict[str, Any]], *, serial_seed: str) -> dict[str, Any]: ...
