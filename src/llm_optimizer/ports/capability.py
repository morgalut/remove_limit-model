"""Capability ports (spec sections 08 and 09).

Adapters register capabilities through these Protocols; the router depends only on
``CapabilityRegistryPort`` so alternative registries (e.g. a persisted one) can be used.
"""

from __future__ import annotations

from typing import Iterable, Protocol, runtime_checkable

from ..domain.capability import Capability
from ..domain.catalog import CatalogEntry


@runtime_checkable
class CapabilitySource(Protocol):
    """Yields capability contracts (e.g. from configs/capabilities/*.json)."""

    def load(self) -> Iterable[Capability]: ...


@runtime_checkable
class CapabilityRegistryPort(Protocol):
    def register(self, cap: Capability) -> Capability: ...
    def get(self, capability_id: str) -> Capability: ...
    def capabilities(self) -> tuple[Capability, ...]: ...
    def providers(self) -> dict[str, tuple[str, ...]]: ...
    def provider_entries(self, cap: Capability) -> tuple[CatalogEntry, ...]: ...
    def digest(self) -> str: ...


@runtime_checkable
class ProviderAdapterPort(Protocol):
    """One adapter per provider library; it maps every capability it serves onto the common
    worker contract (JobSpec/JobResult) so a library is integrated once, not per capability."""

    adapter_id: str

    def capability_ids(self) -> tuple[str, ...]: ...
