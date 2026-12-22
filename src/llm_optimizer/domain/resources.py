"""Resource contracts for the scheduler and memory engine (spec section 09, stage S06).

Three rules are encoded in the types rather than left to the caller:

* **Overcommit is not representable.** A :class:`MemoryPolicy` has a headroom fraction and a maximum
  share of a device; there is no field that permits allocating more than a device holds.
* **An unknown estimate is not admissible.** :class:`ResourceRequest` carries where its numbers came
  from; ``EstimateSource.UNKNOWN`` fails closed at admission instead of defaulting to zero.
* **A KV/prefix cache entry is bound to the exact weights.** :class:`KvCacheKey` includes the model
  weights digest and the adapter digest, so a cache entry can never be reused across different
  weights, adapters, dtypes or access scopes.

Core stays stdlib-only (ADR-001, ADR-008): nothing here imports torch or queries a device.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .canonical import digest_of, is_digest
from .errors import InvariantViolation

GiB = 1024 ** 3


class DeviceKind(str, Enum):
    GPU = "gpu"
    HOST_RAM = "host_ram"
    NVME = "nvme"


class WorkloadClass(str, Enum):
    """Memory policies are kept separate per workload (spec section 09)."""

    TRAINING = "training"
    INFERENCE = "inference"
    FUSION = "fusion"
    EVALUATION = "evaluation"


class EstimateSource(str, Enum):
    MEASURED = "measured"        # observed peak from a previous run of the same semantic key
    ESTIMATED = "estimated"      # derived from a declared capability estimate
    UNKNOWN = "unknown"          # no basis: never admissible


class GpuValidationStatus(str, Enum):
    """Whether GPU behaviour has actually been validated on this host."""

    VALIDATED = "validated"
    BLOCKED_NO_DEVICE = "blocked_no_device"
    BLOCKED_NOT_RUN = "blocked_not_run"


@dataclass(frozen=True)
class Device:
    device_id: str
    kind: DeviceKind
    total_bytes: int
    ordinal: int | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if not self.device_id:
            raise InvariantViolation("device_id is required")
        object.__setattr__(self, "kind", DeviceKind(self.kind))
        if not isinstance(self.total_bytes, int) or isinstance(self.total_bytes, bool) or self.total_bytes <= 0:
            raise InvariantViolation(f"{self.device_id}: total_bytes must be a positive integer")
        if self.kind is DeviceKind.GPU and self.ordinal is None:
            raise InvariantViolation(f"{self.device_id}: a GPU must carry its ordinal")

    def to_dict(self) -> dict[str, Any]:
        return {"device_id": self.device_id, "kind": self.kind.value, "total_bytes": self.total_bytes,
                "ordinal": self.ordinal, "name": self.name}


@dataclass(frozen=True)
class MemoryPolicy:
    """Per-workload admission policy. Overcommit cannot be expressed."""

    workload: WorkloadClass
    headroom_fraction: float = 0.10      # of each device, kept free for fragmentation and the driver
    max_device_fraction: float = 1.0     # the most of one device a single request may hold
    exclusive_gpu: bool = False          # training takes a GPU exclusively
    allow_unknown_estimates: bool = False  # kept explicit so a relaxation is visible in review

    def __post_init__(self) -> None:
        object.__setattr__(self, "workload", WorkloadClass(self.workload))
        if not 0.0 <= self.headroom_fraction <= 0.5:
            raise InvariantViolation("headroom_fraction must be within [0, 0.5]")
        if not 0.0 < self.max_device_fraction <= 1.0:
            raise InvariantViolation("max_device_fraction must be within (0, 1]")
        if self.allow_unknown_estimates:
            raise InvariantViolation("an unknown resource estimate is never admissible (fail closed)")

    def usable_bytes(self, device: Device) -> int:
        """The most of ``device`` that may ever be committed under this policy."""
        return int(device.total_bytes * (1.0 - self.headroom_fraction))

    def per_request_cap(self, device: Device) -> int:
        return int(self.usable_bytes(device) * self.max_device_fraction)

    def to_dict(self) -> dict[str, Any]:
        return {"workload": self.workload.value, "headroom_fraction": self.headroom_fraction,
                "max_device_fraction": self.max_device_fraction, "exclusive_gpu": self.exclusive_gpu}


# Defaults per spec section 09: training owns a GPU; inference shares one; fusion is host/disk heavy.
DEFAULT_POLICIES: Mapping[WorkloadClass, MemoryPolicy] = {
    WorkloadClass.TRAINING: MemoryPolicy(WorkloadClass.TRAINING, headroom_fraction=0.10,
                                         max_device_fraction=1.0, exclusive_gpu=True),
    WorkloadClass.INFERENCE: MemoryPolicy(WorkloadClass.INFERENCE, headroom_fraction=0.10,
                                          max_device_fraction=0.90, exclusive_gpu=False),
    WorkloadClass.FUSION: MemoryPolicy(WorkloadClass.FUSION, headroom_fraction=0.15,
                                       max_device_fraction=0.50, exclusive_gpu=False),
    WorkloadClass.EVALUATION: MemoryPolicy(WorkloadClass.EVALUATION, headroom_fraction=0.10,
                                           max_device_fraction=0.50, exclusive_gpu=False),
}


@dataclass(frozen=True)
class ResourceRequest:
    """What one unit of work needs. Sizes are bytes; zero means 'none of that resource'."""

    request_id: str
    workload: WorkloadClass
    vram_bytes: int = 0
    host_ram_bytes: int = 0
    disk_bytes: int = 0
    estimate_source: EstimateSource = EstimateSource.UNKNOWN
    semantic_key: str | None = None  # the S05 key this work belongs to, for measured-peak lookup

    def __post_init__(self) -> None:
        if not self.request_id:
            raise InvariantViolation("request_id is required")
        object.__setattr__(self, "workload", WorkloadClass(self.workload))
        object.__setattr__(self, "estimate_source", EstimateSource(self.estimate_source))
        for field in ("vram_bytes", "host_ram_bytes", "disk_bytes"):
            value = getattr(self, field)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise InvariantViolation(f"{field} must be a non-negative integer")
        if self.vram_bytes == self.host_ram_bytes == self.disk_bytes == 0:
            raise InvariantViolation("a request must ask for at least one resource")
        if self.semantic_key is not None and not is_digest(self.semantic_key):
            raise InvariantViolation("semantic_key must be a sha256 digest when given")

    @property
    def needs_gpu(self) -> bool:
        return self.vram_bytes > 0

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "workload": self.workload.value,
                "vram_bytes": self.vram_bytes, "host_ram_bytes": self.host_ram_bytes,
                "disk_bytes": self.disk_bytes, "estimate_source": self.estimate_source.value,
                "semantic_key": self.semantic_key}


@dataclass(frozen=True)
class Placement:
    resource: str   # a device_id
    amount: int


@dataclass(frozen=True)
class AdmissionDecision:
    """Why a request was admitted or refused. Refusals always carry at least one reason."""

    request_id: str
    admitted: bool
    placements: tuple[Placement, ...] = ()
    reasons: tuple[str, ...] = ()
    lease_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.admitted and not self.reasons:
            raise InvariantViolation("a refused admission must explain itself")
        if self.admitted and self.reasons:
            raise InvariantViolation("an admitted request must not carry refusal reasons")

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "admitted": self.admitted,
                "placements": [{"resource": p.resource, "amount": p.amount} for p in self.placements],
                "reasons": list(self.reasons), "lease_ids": list(self.lease_ids)}


@dataclass(frozen=True)
class KvCacheKey:
    """Identity of a KV/prefix cache entry. Binds the exact weights, adapter, dtype and scope."""

    weights_digest: str
    tokenizer_digest: str
    dtype: str
    prefix_digest: str
    adapter_digest: str | None = None
    scope: str = "optimizer"

    def __post_init__(self) -> None:
        for field in ("weights_digest", "tokenizer_digest", "prefix_digest"):
            if not is_digest(getattr(self, field)):
                raise InvariantViolation(f"{field} must be a sha256 digest")
        if self.adapter_digest is not None and not is_digest(self.adapter_digest):
            raise InvariantViolation("adapter_digest must be a sha256 digest or None")
        if not self.dtype or not self.scope:
            raise InvariantViolation("dtype and scope are required")

    def to_dict(self) -> dict[str, Any]:
        return {"weights_digest": self.weights_digest, "tokenizer_digest": self.tokenizer_digest,
                "dtype": self.dtype, "prefix_digest": self.prefix_digest,
                "adapter_digest": self.adapter_digest, "scope": self.scope}

    def key(self) -> str:
        return digest_of(self.to_dict())
