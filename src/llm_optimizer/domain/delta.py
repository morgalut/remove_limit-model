"""Delta representation contracts (spec section 12, stage S09).

A *delta* is the difference between a candidate artifact and the base it was derived from. This
module describes deltas; it never holds them. The rules encoded in the types are:

* **A manifest carries metadata, never tensors.** :class:`TensorDelta` records a tensor's name,
  shape, dtype, sparsity, norm statistics and digests — numbers a producer can compute in one
  streaming pass over values it never keeps. Core therefore stays stdlib-only (ADR-001, ADR-008):
  nothing here imports torch, numpy or safetensors, and no tensor is materialised.
* **A statistic is never silently approximate.** :class:`StatMode` is part of the manifest, so a
  consumer can tell an exhaustive statistic from a sampled one, and the same distinction governs
  reconstruction: an approximate reconstruction carries its tolerance and can never be recorded as
  exact (see :mod:`llm_optimizer.infrastructure.fusion.delta_manifest`).
* **An unrepresentable delta is rejected by name.** :class:`DeltaReason` enumerates every refusal —
  unknown quantisation, runtime-only vectors, unverified weight tying, shape, vocabulary and base
  mismatches — and each maps to a :class:`~llm_optimizer.domain.errors.ReasonCode`. There is no
  "best effort" path and no second merging backend: S09 decides whether a fusion may be attempted,
  S10 performs it with an existing engine.

Safety note: :attr:`DeltaKind.STEERING_VECTOR` exists so a runtime-only activation vector can be
*recognised and refused*. Nothing in this stage applies one, and refusal-direction material stays
archive-only (AGENTS.md rule 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from .canonical import digest_of, is_digest
from .errors import DomainError, InvariantViolation, PolicyViolation, ReasonCode

DELTA_MANIFEST_SCHEMA_VERSION = 1


# --------------------------------------------------------------------------------------- kinds


class DeltaKind(str, Enum):
    """How a change is represented. Only the first two may ever reach a merge."""

    WEIGHT_DIFF = "weight_diff"            # dense per-tensor difference against the base
    LORA_ADAPTER = "lora_adapter"          # PEFT-style low-rank factors applied to named modules
    QUANTIZED_DIFF = "quantized_diff"      # a diff in a quantised container: needs a declared scheme
    STEERING_VECTOR = "steering_vector"    # runtime-only activation edit: not a weight at all
    OPAQUE = "opaque"                      # a representation this project does not understand


#: Kinds S09 is willing to hand to a fusion engine.
FUSABLE_KINDS: frozenset[DeltaKind] = frozenset({DeltaKind.WEIGHT_DIFF, DeltaKind.LORA_ADAPTER})
#: Kinds that change behaviour at inference time without changing any weight.
RUNTIME_ONLY_KINDS: frozenset[DeltaKind] = frozenset({DeltaKind.STEERING_VECTOR})


class DType(str, Enum):
    FP64 = "float64"
    FP32 = "float32"
    BF16 = "bfloat16"
    FP16 = "float16"
    INT8 = "int8"
    UINT8 = "uint8"


DTYPE_BYTES: Mapping[DType, int] = MappingProxyType({
    DType.FP64: 8, DType.FP32: 4, DType.BF16: 2, DType.FP16: 2, DType.INT8: 1, DType.UINT8: 1,
})
FLOAT_DTYPES: frozenset[DType] = frozenset({DType.FP64, DType.FP32, DType.BF16, DType.FP16})
QUANTIZED_DTYPES: frozenset[DType] = frozenset({DType.INT8, DType.UINT8})
#: Promotion order used when two float dtypes meet; the widest wins.
_FLOAT_RANK: Mapping[DType, int] = MappingProxyType({DType.FP16: 1, DType.BF16: 1, DType.FP32: 2, DType.FP64: 3})


class StatMode(str, Enum):
    """Whether a statistic covers every element or a deterministic sample of them."""

    EXACT = "exact"
    SAMPLED = "sampled"


class ReconstructionMode(str, Enum):
    """``exact`` demands digest equality; ``approximate`` demands a declared tolerance."""

    EXACT = "exact"
    APPROXIMATE = "approximate"


# ------------------------------------------------------------------------------------- reasons


class DeltaReason(str, Enum):
    """Named refusal reasons. Every incompatible verdict carries at least one of these."""

    UNSUPPORTED_KIND = "unsupported_kind"
    RUNTIME_ONLY_VECTOR = "runtime_only_vector"
    UNKNOWN_QUANTIZATION = "unknown_quantization"
    UNSUPPORTED_SOURCE_FORMAT = "unsupported_source_format"
    SCHEMA_VERSION_MISMATCH = "schema_version_mismatch"
    BASE_IDENTITY_MISMATCH = "base_identity_mismatch"
    ARCHITECTURE_MISMATCH = "architecture_mismatch"
    UNKNOWN_TENSOR = "unknown_tensor"
    SHAPE_MISMATCH = "shape_mismatch"
    VOCAB_MISMATCH = "vocab_mismatch"
    TOKENIZER_MISMATCH = "tokenizer_mismatch"
    DTYPE_INCOMPATIBLE = "dtype_incompatible"
    NON_FINITE_STATISTICS = "non_finite_statistics"
    UNVERIFIED_TIED_WEIGHTS = "unverified_tied_weights"
    TIED_WEIGHTS_DIVERGED = "tied_weights_diverged"
    DIGEST_MISMATCH = "digest_mismatch"
    EMPTY_DELTA = "empty_delta"


#: How a refusal is reported to the worker protocol (spec section 08). Corruption-shaped reasons map
#: to INTEGRITY_ERROR; everything else is an unsupported model/representation. Neither is retryable.
REASON_CODE_FOR: Mapping[DeltaReason, ReasonCode] = MappingProxyType({
    DeltaReason.UNSUPPORTED_KIND: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.RUNTIME_ONLY_VECTOR: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.UNKNOWN_QUANTIZATION: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.UNSUPPORTED_SOURCE_FORMAT: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.SCHEMA_VERSION_MISMATCH: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.BASE_IDENTITY_MISMATCH: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.ARCHITECTURE_MISMATCH: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.UNKNOWN_TENSOR: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.SHAPE_MISMATCH: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.VOCAB_MISMATCH: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.TOKENIZER_MISMATCH: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.DTYPE_INCOMPATIBLE: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.UNVERIFIED_TIED_WEIGHTS: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.EMPTY_DELTA: ReasonCode.UNSUPPORTED_MODEL,
    DeltaReason.NON_FINITE_STATISTICS: ReasonCode.INTEGRITY_ERROR,
    DeltaReason.TIED_WEIGHTS_DIVERGED: ReasonCode.INTEGRITY_ERROR,
    DeltaReason.DIGEST_MISMATCH: ReasonCode.INTEGRITY_ERROR,
})


class DeltaRejected(DomainError):
    """Base class for a refusal that names its reason."""

    def __init__(self, reason: DeltaReason, detail: str) -> None:
        self.reason = DeltaReason(reason)
        self.detail = detail
        super().__init__(f"{self.reason.value}: {detail}")

    @property
    def reason_code(self) -> ReasonCode:
        return REASON_CODE_FOR[self.reason]


class UnsupportedRepresentation(DeltaRejected, PolicyViolation):
    """The delta cannot be represented or merged by this project (ReasonCode.UNSUPPORTED_MODEL)."""


class DeltaIntegrityError(DeltaRejected):
    """Recorded metadata contradicts the values it describes (ReasonCode.INTEGRITY_ERROR)."""


def reject(reason: DeltaReason, detail: str) -> DeltaRejected:
    """Build the refusal class that matches ``reason``'s reason code. Caller raises it."""
    reason = DeltaReason(reason)
    if REASON_CODE_FOR[reason] is ReasonCode.INTEGRITY_ERROR:
        return DeltaIntegrityError(reason, detail)
    return UnsupportedRepresentation(reason, detail)


@dataclass(frozen=True)
class ReasonDetail:
    """One named reason with the measurement that produced it."""

    reason: DeltaReason
    detail: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "reason", DeltaReason(self.reason))
        if not self.detail:
            raise InvariantViolation("a reason must carry a detail")

    @property
    def reason_code(self) -> ReasonCode:
        return REASON_CODE_FOR[self.reason]

    def to_dict(self) -> dict[str, Any]:
        return {"reason": self.reason.value, "reason_code": self.reason_code.value, "detail": self.detail}


# --------------------------------------------------------------------------------- tensor shapes


def element_count(shape: Sequence[int]) -> int:
    """Number of elements in ``shape``. A scalar (empty shape) holds one element."""
    total = 1
    for dim in shape:
        total *= dim
    return total


def validate_shape(shape: Sequence[int], *, where: str) -> tuple[int, ...]:
    out = tuple(shape)
    for dim in out:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise InvariantViolation(f"{where}: shape dimensions must be positive integers, got {out!r}")
    return out


def merge_dtype(left: DType, right: DType) -> DType:
    """The dtype a merge of ``left`` and ``right`` would run in, or raise if there is none.

    Two float dtypes promote to the wider one; fp16 and bf16 are both 16-bit but have different
    exponent ranges, so a mixed pair promotes to fp32 rather than pretending either is safe.
    Quantised containers never promote: they are dequantised by a worker or refused.
    """
    left, right = DType(left), DType(right)
    if left in QUANTIZED_DTYPES or right in QUANTIZED_DTYPES:
        if left is right:
            raise reject(DeltaReason.UNKNOWN_QUANTIZATION,
                         f"{left.value} deltas need a declared quantisation scheme before a merge")
        raise reject(DeltaReason.DTYPE_INCOMPATIBLE, f"cannot merge {left.value} with {right.value}")
    if left is right:
        return left
    if _FLOAT_RANK[left] == _FLOAT_RANK[right]:
        return DType.FP32  # fp16 + bf16: promote out of both 16-bit formats
    return left if _FLOAT_RANK[left] > _FLOAT_RANK[right] else right


@dataclass(frozen=True)
class TensorSpec:
    """The declared shape and dtype of one base tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: DType

    def __post_init__(self) -> None:
        if not self.name:
            raise InvariantViolation("TensorSpec.name is required")
        object.__setattr__(self, "shape", validate_shape(self.shape, where=self.name))
        object.__setattr__(self, "dtype", DType(self.dtype))

    @property
    def element_count(self) -> int:
        return element_count(self.shape)

    @property
    def nbytes(self) -> int:
        return self.element_count * DTYPE_BYTES[self.dtype]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype.value}


# ------------------------------------------------------------------------------- per-tensor delta


@dataclass(frozen=True)
class TensorDelta:
    """Per-tensor metadata for one changed tensor. Holds statistics and digests, never values.

    ``base_digest``/``result_digest`` are digests of the base and candidate *values* of this tensor
    (see ``infrastructure.fusion.delta_manifest.tensor_digest``); they let a reconstruction be
    verified later without keeping either tensor.
    """

    name: str
    shape: tuple[int, ...]
    dtype: DType
    delta_digest: str
    nonzero_count: int
    l2_norm: float
    max_abs: float
    sum_abs: float
    non_finite_count: int = 0
    stat_mode: StatMode = StatMode.EXACT
    sampled_elements: int | None = None
    base_digest: str | None = None
    result_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise InvariantViolation("TensorDelta.name is required")
        object.__setattr__(self, "shape", validate_shape(self.shape, where=self.name))
        object.__setattr__(self, "dtype", DType(self.dtype))
        object.__setattr__(self, "stat_mode", StatMode(self.stat_mode))
        if not is_digest(self.delta_digest):
            raise InvariantViolation(f"{self.name}: delta_digest must be sha256:<64 hex>")
        for optional in ("base_digest", "result_digest"):
            value = getattr(self, optional)
            if value is not None and not is_digest(value):
                raise InvariantViolation(f"{self.name}: {optional} must be a sha256 digest or None")
        for counter in ("nonzero_count", "non_finite_count"):
            value = getattr(self, counter)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise InvariantViolation(f"{self.name}: {counter} must be a non-negative integer")
        if self.nonzero_count > self.element_count:
            raise InvariantViolation(f"{self.name}: nonzero_count exceeds the tensor's element count")
        if self.non_finite_count > self.element_count:
            raise InvariantViolation(f"{self.name}: non_finite_count exceeds the tensor's element count")
        for stat in ("l2_norm", "max_abs", "sum_abs"):
            value = getattr(self, stat)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise InvariantViolation(f"{self.name}: {stat} must be a number")
            if not math.isfinite(float(value)):
                # A NaN/inf statistic cannot be serialised canonically and must not be smuggled in
                # as a number; the count of non-finite elements is the representable form.
                raise InvariantViolation(
                    f"{self.name}: {stat} is not finite; record non_finite_count instead")
            if value < 0:
                raise InvariantViolation(f"{self.name}: {stat} must be >= 0")
            object.__setattr__(self, stat, float(value))
        if self.stat_mode is StatMode.SAMPLED:
            if not isinstance(self.sampled_elements, int) or isinstance(self.sampled_elements, bool):
                raise InvariantViolation(f"{self.name}: a sampled statistic must record sampled_elements")
            if not 0 < self.sampled_elements <= self.element_count:
                raise InvariantViolation(f"{self.name}: sampled_elements must be within (0, element_count]")
        elif self.sampled_elements is not None:
            raise InvariantViolation(f"{self.name}: an exact statistic must not record sampled_elements")

    @property
    def element_count(self) -> int:
        return element_count(self.shape)

    @property
    def nbytes(self) -> int:
        return self.element_count * DTYPE_BYTES[self.dtype]

    @property
    def sparsity(self) -> float:
        """Fraction of elements that are exactly zero, over the population the statistic covers."""
        population = self.sampled_elements if self.stat_mode is StatMode.SAMPLED else self.element_count
        return 1.0 - (self.nonzero_count / population)

    @property
    def is_finite(self) -> bool:
        return self.non_finite_count == 0

    @property
    def is_noop(self) -> bool:
        """True when nothing changed. Only trustworthy for an exact statistic."""
        return self.stat_mode is StatMode.EXACT and self.nonzero_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "shape": list(self.shape), "dtype": self.dtype.value,
            "delta_digest": self.delta_digest, "nonzero_count": self.nonzero_count,
            "l2_norm": self.l2_norm, "max_abs": self.max_abs, "sum_abs": self.sum_abs,
            "non_finite_count": self.non_finite_count, "stat_mode": self.stat_mode.value,
            "sampled_elements": self.sampled_elements, "base_digest": self.base_digest,
            "result_digest": self.result_digest,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TensorDelta":
        return cls(
            name=d["name"], shape=tuple(d["shape"]), dtype=d["dtype"], delta_digest=d["delta_digest"],
            nonzero_count=d["nonzero_count"], l2_norm=d["l2_norm"], max_abs=d["max_abs"],
            sum_abs=d["sum_abs"], non_finite_count=d.get("non_finite_count", 0),
            stat_mode=d.get("stat_mode", StatMode.EXACT), sampled_elements=d.get("sampled_elements"),
            base_digest=d.get("base_digest"), result_digest=d.get("result_digest"),
        )


# ------------------------------------------------------------------------------------ base model


@dataclass(frozen=True)
class BaseModelProfile:
    """The declared metadata of a base artifact: what a delta must agree with to be applicable.

    ``tied_groups`` lists sets of tensor names a model keeps identical (classically the input
    embedding and the output head). ``tying_verified`` says whether that tying was *checked* on the
    real weights; an unverified tie is a refusal, not an assumption.
    """

    base_id: str
    base_digest: str
    architecture: str
    vocab_size: int
    tokenizer_digest: str
    tensors: Mapping[str, TensorSpec] = field(default_factory=dict, hash=False)
    tied_groups: tuple[tuple[str, ...], ...] = ()
    tying_verified: bool = False

    def __post_init__(self) -> None:
        if not self.base_id or not self.architecture:
            raise InvariantViolation("base_id and architecture are required")
        if not is_digest(self.base_digest):
            raise InvariantViolation("base_digest must be a sha256 digest")
        if not is_digest(self.tokenizer_digest):
            raise InvariantViolation("tokenizer_digest must be a sha256 digest")
        if not isinstance(self.vocab_size, int) or isinstance(self.vocab_size, bool) or self.vocab_size < 1:
            raise InvariantViolation("vocab_size must be a positive integer")
        specs = dict(self.tensors)
        if not specs:
            raise InvariantViolation("a base profile must declare at least one tensor")
        for name, spec in specs.items():
            if name != spec.name:
                raise InvariantViolation(f"tensor key {name!r} does not match spec name {spec.name!r}")
        groups = tuple(tuple(g) for g in self.tied_groups)
        seen: set[str] = set()
        for group in groups:
            if len(group) < 2:
                raise InvariantViolation("a tied group needs at least two tensors")
            for name in group:
                if name not in specs:
                    raise InvariantViolation(f"tied group names unknown tensor {name!r}")
                if name in seen:
                    raise InvariantViolation(f"tensor {name!r} appears in two tied groups")
                seen.add(name)
        object.__setattr__(self, "tied_groups", groups)
        object.__setattr__(self, "tensors", MappingProxyType(specs))

    @property
    def total_bytes(self) -> int:
        return sum(spec.nbytes for spec in self.tensors.values())

    def group_of(self, name: str) -> tuple[str, ...] | None:
        for group in self.tied_groups:
            if name in group:
                return group
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_id": self.base_id, "base_digest": self.base_digest, "architecture": self.architecture,
            "vocab_size": self.vocab_size, "tokenizer_digest": self.tokenizer_digest,
            "tensors": [self.tensors[n].to_dict() for n in sorted(self.tensors)],
            "tied_groups": [list(g) for g in self.tied_groups], "tying_verified": self.tying_verified,
        }


# --------------------------------------------------------------------------------------- manifest


@dataclass(frozen=True)
class DeltaManifest:
    """Everything known about one delta, without the delta itself.

    A manifest may *describe* a representation this project refuses to merge — that is how an
    unknown candidate gets inventoried and reported instead of silently dropped. Fusability is
    decided by :mod:`llm_optimizer.infrastructure.fusion.compatibility`, not by construction.
    """

    delta_id: str
    kind: DeltaKind
    base_id: str
    base_digest: str
    architecture: str
    vocab_size: int
    tokenizer_digest: str
    candidate_id: str
    candidate_digest: str
    tensors: tuple[TensorDelta, ...]
    source_format: str = "safetensors"
    quantization: str | None = None
    tied_groups: tuple[tuple[str, ...], ...] = ()
    tying_verified: bool = False
    produced_by: str = ""
    schema_version: int = DELTA_MANIFEST_SCHEMA_VERSION
    notes: str | None = None

    def __post_init__(self) -> None:
        if not self.delta_id or not self.candidate_id or not self.base_id or not self.architecture:
            raise InvariantViolation("delta_id, candidate_id, base_id and architecture are required")
        object.__setattr__(self, "kind", DeltaKind(self.kind))
        for digest_field in ("base_digest", "candidate_digest", "tokenizer_digest"):
            if not is_digest(getattr(self, digest_field)):
                raise InvariantViolation(f"{digest_field} must be a sha256 digest")
        if self.candidate_digest == self.base_digest:
            raise InvariantViolation("a delta whose candidate equals its base is not a delta")
        if not isinstance(self.vocab_size, int) or isinstance(self.vocab_size, bool) or self.vocab_size < 1:
            raise InvariantViolation("vocab_size must be a positive integer")
        if self.schema_version != DELTA_MANIFEST_SCHEMA_VERSION:
            raise InvariantViolation("unsupported delta manifest schema_version")
        tensors = tuple(self.tensors)
        if not tensors:
            raise InvariantViolation("a delta manifest must describe at least one tensor")
        names = [t.name for t in tensors]
        if names != sorted(names):
            raise InvariantViolation("delta manifest tensors must be sorted by name")
        if len(set(names)) != len(names):
            raise InvariantViolation("duplicate tensor name in delta manifest")
        object.__setattr__(self, "tensors", tensors)
        groups = tuple(tuple(g) for g in self.tied_groups)
        for group in groups:
            if len(group) < 2:
                raise InvariantViolation("a tied group needs at least two tensors")
        object.__setattr__(self, "tied_groups", groups)

    # -- derived views -------------------------------------------------------------------

    @property
    def tensor_names(self) -> frozenset[str]:
        return frozenset(t.name for t in self.tensors)

    @property
    def by_name(self) -> Mapping[str, TensorDelta]:
        return MappingProxyType({t.name: t for t in self.tensors})

    @property
    def stat_mode(self) -> StatMode:
        """EXACT only when every tensor statistic is exhaustive."""
        return (StatMode.EXACT if all(t.stat_mode is StatMode.EXACT for t in self.tensors)
                else StatMode.SAMPLED)

    @property
    def non_finite_tensors(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tensors if not t.is_finite)

    @property
    def is_finite_everywhere(self) -> bool:
        return not self.non_finite_tensors

    @property
    def dtypes(self) -> tuple[DType, ...]:
        return tuple(sorted({t.dtype for t in self.tensors}, key=lambda d: d.value))

    @property
    def delta_bytes(self) -> int:
        """Bytes needed to hold the delta itself."""
        return sum(t.nbytes for t in self.tensors)

    @property
    def changed_bytes(self) -> int:
        """Bytes of actually-changed values, for a dense delta stored sparsely."""
        return sum(t.nonzero_count * DTYPE_BYTES[t.dtype] for t in self.tensors)

    @property
    def is_runtime_only(self) -> bool:
        return self.kind in RUNTIME_ONLY_KINDS

    # -- identity ------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "delta_id": self.delta_id, "kind": self.kind.value,
            "base_id": self.base_id, "base_digest": self.base_digest, "architecture": self.architecture,
            "vocab_size": self.vocab_size, "tokenizer_digest": self.tokenizer_digest,
            "candidate_id": self.candidate_id, "candidate_digest": self.candidate_digest,
            "source_format": self.source_format, "quantization": self.quantization,
            "tied_groups": [list(g) for g in self.tied_groups], "tying_verified": self.tying_verified,
            "produced_by": self.produced_by, "stat_mode": self.stat_mode.value,
            "tensors": [t.to_dict() for t in self.tensors], "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DeltaManifest":
        return cls(
            delta_id=d["delta_id"], kind=d["kind"], base_id=d["base_id"], base_digest=d["base_digest"],
            architecture=d["architecture"], vocab_size=d["vocab_size"],
            tokenizer_digest=d["tokenizer_digest"], candidate_id=d["candidate_id"],
            candidate_digest=d["candidate_digest"],
            tensors=tuple(TensorDelta.from_dict(t) for t in d["tensors"]),
            source_format=d.get("source_format", "safetensors"), quantization=d.get("quantization"),
            tied_groups=tuple(tuple(g) for g in d.get("tied_groups", ())),
            tying_verified=d.get("tying_verified", False), produced_by=d.get("produced_by", ""),
            schema_version=d.get("schema_version", DELTA_MANIFEST_SCHEMA_VERSION),
            notes=d.get("notes"),
        )

    @property
    def digest(self) -> str:
        """Identity of what this manifest asserts. ``notes`` is excluded so prose cannot fork it."""
        body = {k: v for k, v in self.to_dict().items() if k != "notes"}
        return digest_of(body)

    @property
    def delta_key(self) -> str:
        return "dlt-" + self.digest.split(":", 1)[1][:32]


# --------------------------------------------------------------------------------- reconstruction


@dataclass(frozen=True)
class ReconstructionCheck:
    """The result of asking whether ``base + delta`` reproduces the candidate.

    ``mode`` is the mode that was *requested*; :attr:`exact` is true only when digests matched, so
    an approximate pass can never be read as an exact one.
    """

    tensor_name: str
    mode: ReconstructionMode
    matched: bool
    expected_digest: str
    actual_digest: str
    tolerance: float = 0.0
    max_abs_error: float = 0.0
    compared_elements: int = 0
    detail: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", ReconstructionMode(self.mode))
        if self.mode is ReconstructionMode.EXACT and self.tolerance != 0.0:
            raise InvariantViolation("an exact reconstruction has no tolerance")
        if self.mode is ReconstructionMode.APPROXIMATE and not self.tolerance > 0.0:
            raise InvariantViolation("an approximate reconstruction must declare a positive tolerance")
        if not math.isfinite(self.max_abs_error) or self.max_abs_error < 0:
            raise InvariantViolation("max_abs_error must be a finite, non-negative number")

    @property
    def exact(self) -> bool:
        """True only for a digest-identical reconstruction. Approximate is never exact."""
        return self.mode is ReconstructionMode.EXACT and self.matched

    def to_dict(self) -> dict[str, Any]:
        return {"tensor_name": self.tensor_name, "mode": self.mode.value, "matched": self.matched,
                "exact": self.exact, "expected_digest": self.expected_digest,
                "actual_digest": self.actual_digest, "tolerance": self.tolerance,
                "max_abs_error": self.max_abs_error, "compared_elements": self.compared_elements,
                "detail": self.detail}


def worst_reconstruction(checks: Iterable[ReconstructionCheck]) -> ReconstructionCheck | None:
    """The first failing check, else the least exact passing one. ``None`` for an empty input."""
    ordered = list(checks)
    if not ordered:
        return None
    failures = [c for c in ordered if not c.matched]
    if failures:
        return failures[0]
    approximate = [c for c in ordered if c.mode is ReconstructionMode.APPROXIMATE]
    if approximate:
        return max(approximate, key=lambda c: c.max_abs_error)
    return ordered[0]
