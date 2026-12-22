"""Runtime / dependency ports (spec section 07). Implemented by infrastructure/build."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..domain.license import LicenseDecision
from ..domain.runtime import HashedLock, RuntimeProfile


@runtime_checkable
class LockParserPort(Protocol):
    def parse_file(self, path: Path) -> HashedLock: ...


@runtime_checkable
class WheelhousePort(Protocol):
    def verify(self, wheelhouse: Path, lock: HashedLock, profile: RuntimeProfile) -> Any: ...  # VerificationReport
    def size_report(self, wheelhouse: Path, lock: HashedLock, profile: RuntimeProfile) -> dict[str, Any]: ...


@runtime_checkable
class OfflineInstallerPort(Protocol):
    def plan(self, *, venv_python: Path, wheelhouse: Path, lock_path: Path, profile: RuntimeProfile,
             license_decisions: dict[str, LicenseDecision]) -> Any: ...  # OfflineInstallPlan


@runtime_checkable
class HostProfilePort(Protocol):
    def detect(self) -> RuntimeProfile: ...
