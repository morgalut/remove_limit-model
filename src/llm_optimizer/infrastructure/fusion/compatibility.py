"""Compatibility analysis over declared delta metadata (stage S09).

Compatibility here is a decision about *metadata*, taken before any tensor is loaded and before any
fusion engine is started. Two questions are answered:

* **Is this delta applicable to its base?** — same base identity, known tensors, matching shapes,
  matching vocabulary and tokenizer, a dtype that can be merged, finite statistics, and weight tying
  that was actually verified.
* **Could these two deltas be merged with one another?** — the pairwise matrix, where every
  incompatible cell carries at least one named reason.

Nothing here decides *how* to merge: overlap statistics are advisory (see :mod:`.conflict`) and the
merge itself belongs to S10 using an existing engine. A verdict of compatible is permission to try,
not a prediction of quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ...domain.canonical import digest_of
from ...domain.delta import (
    FUSABLE_KINDS,
    BaseModelProfile,
    DeltaKind,
    DeltaManifest,
    DeltaRejected,
    DeltaReason,
    DType,
    DTYPE_BYTES,
    ReasonDetail,
    StatMode,
    merge_dtype,
)
from ...domain.errors import InvariantViolation
from ...domain.resources import EstimateSource, ResourceRequest, WorkloadClass


@dataclass(frozen=True)
class CompatibilityVerdict:
    """Whether two things may be combined, and why not when they may not.

    ``advisories`` are observations that do not block — a sampled statistic, a dtype promotion, an
    unusually large change — and are reported so a reviewer sees them rather than discovers them.
    """

    left: str
    right: str
    compatible: bool
    reasons: tuple[ReasonDetail, ...] = ()
    advisories: tuple[str, ...] = ()
    merge_dtype: DType | None = None

    def __post_init__(self) -> None:
        if not self.left or not self.right:
            raise InvariantViolation("a verdict names both sides")
        if self.compatible and self.reasons:
            raise InvariantViolation("a compatible verdict must carry no blocking reasons")
        if not self.compatible and not self.reasons:
            raise InvariantViolation("an incompatible verdict must name at least one reason")

    @property
    def reason_values(self) -> tuple[DeltaReason, ...]:
        return tuple(r.reason for r in self.reasons)

    def has(self, reason: DeltaReason) -> bool:
        return DeltaReason(reason) in self.reason_values

    def to_dict(self) -> dict[str, Any]:
        return {"left": self.left, "right": self.right, "compatible": self.compatible,
                "reasons": [r.to_dict() for r in self.reasons], "advisories": list(self.advisories),
                "merge_dtype": self.merge_dtype.value if self.merge_dtype else None}


def _dtype_verdict(reasons: list[ReasonDetail], advisories: list[str],
                   left_name: str, left: DType, right_name: str, right: DType) -> DType | None:
    try:
        promoted = merge_dtype(left, right)
    except DeltaRejected as exc:
        reasons.append(ReasonDetail(exc.reason, exc.detail))
        return None
    if promoted is not left or promoted is not right:
        advisories.append(f"{left_name} {left.value} + {right_name} {right.value} "
                          f"would be merged in {promoted.value}")
    return promoted


# ------------------------------------------------------------------------------ delta vs base


def check_against_base(manifest: DeltaManifest, base: BaseModelProfile) -> CompatibilityVerdict:
    """Decide whether ``manifest`` may be applied to ``base`` at all."""
    reasons: list[ReasonDetail] = []
    advisories: list[str] = []

    if manifest.kind in FUSABLE_KINDS:
        pass
    elif manifest.is_runtime_only:
        reasons.append(ReasonDetail(
            DeltaReason.RUNTIME_ONLY_VECTOR,
            f"{manifest.delta_id} is a {manifest.kind.value}: a runtime activation edit, not a "
            "weight change; it cannot be fused and is not applied by this project"))
    elif manifest.kind is DeltaKind.QUANTIZED_DIFF:
        reasons.append(ReasonDetail(
            DeltaReason.UNKNOWN_QUANTIZATION,
            f"{manifest.delta_id} carries quantisation {manifest.quantization or 'undeclared'!r}, "
            "which has not been validated"))
    else:
        reasons.append(ReasonDetail(DeltaReason.UNSUPPORTED_KIND,
                                    f"{manifest.delta_id} has kind {manifest.kind.value}"))

    if manifest.base_id != base.base_id or manifest.base_digest != base.base_digest:
        reasons.append(ReasonDetail(
            DeltaReason.BASE_IDENTITY_MISMATCH,
            f"{manifest.delta_id} declares base {manifest.base_id}@{manifest.base_digest}, "
            f"profile is {base.base_id}@{base.base_digest}"))
    if manifest.architecture != base.architecture:
        reasons.append(ReasonDetail(
            DeltaReason.ARCHITECTURE_MISMATCH,
            f"{manifest.delta_id} is for {manifest.architecture!r}, base is {base.architecture!r}"))
    if manifest.vocab_size != base.vocab_size:
        reasons.append(ReasonDetail(
            DeltaReason.VOCAB_MISMATCH,
            f"{manifest.delta_id} declares vocab_size {manifest.vocab_size}, base has {base.vocab_size}"))
    if manifest.tokenizer_digest != base.tokenizer_digest:
        reasons.append(ReasonDetail(
            DeltaReason.TOKENIZER_MISMATCH,
            f"{manifest.delta_id} was produced with tokenizer {manifest.tokenizer_digest}, "
            f"base uses {base.tokenizer_digest}"))

    for delta in manifest.tensors:
        spec = base.tensors.get(delta.name)
        if spec is None:
            reasons.append(ReasonDetail(DeltaReason.UNKNOWN_TENSOR,
                                        f"{manifest.delta_id}: {delta.name!r} is not a tensor of "
                                        f"base {base.base_id}"))
            continue
        if tuple(delta.shape) != tuple(spec.shape):
            reasons.append(ReasonDetail(
                DeltaReason.SHAPE_MISMATCH,
                f"{manifest.delta_id}: {delta.name} has shape {list(delta.shape)}, "
                f"base declares {list(spec.shape)}"))
        if delta.dtype is not spec.dtype:
            _dtype_verdict(reasons, advisories, manifest.delta_id, delta.dtype, base.base_id, spec.dtype)
        if not delta.is_finite:
            reasons.append(ReasonDetail(
                DeltaReason.NON_FINITE_STATISTICS,
                f"{manifest.delta_id}: {delta.name} holds {delta.non_finite_count} non-finite "
                "element(s); a NaN or inf weight is never merged"))
        if delta.stat_mode is StatMode.SAMPLED:
            advisories.append(f"{delta.name}: statistics are sampled "
                              f"({delta.sampled_elements}/{delta.element_count} elements), so "
                              "sparsity and norms are estimates")

    reasons.extend(_tying_reasons(manifest, base))

    return CompatibilityVerdict(left=manifest.delta_id, right=base.base_id,
                                compatible=not reasons, reasons=tuple(reasons),
                                advisories=tuple(advisories))


def _tying_reasons(manifest: DeltaManifest, base: BaseModelProfile) -> list[ReasonDetail]:
    """Tied weights must be verified, and a delta must change every member of a group alike.

    If a model ties the embedding to the output head and a delta changes only one of them, applying
    it either breaks the tie or silently doubles the change, depending on the loader. Neither is a
    guess this project makes.
    """
    out: list[ReasonDetail] = []
    touched = manifest.tensor_names
    by_name = manifest.by_name
    for group in base.tied_groups:
        members = [n for n in group if n in touched]
        if not members:
            continue
        if not (base.tying_verified and manifest.tying_verified):
            out.append(ReasonDetail(
                DeltaReason.UNVERIFIED_TIED_WEIGHTS,
                f"{manifest.delta_id}: {sorted(members)} belong to tied group {list(group)} whose "
                "tying has not been verified on the real weights"))
            continue
        if len(members) != len(group):
            out.append(ReasonDetail(
                DeltaReason.TIED_WEIGHTS_DIVERGED,
                f"{manifest.delta_id}: tied group {list(group)} is only partly changed "
                f"({sorted(members)}); the tie would be broken"))
            continue
        digests = {by_name[n].delta_digest for n in members}
        if len(digests) != 1:
            out.append(ReasonDetail(
                DeltaReason.TIED_WEIGHTS_DIVERGED,
                f"{manifest.delta_id}: tied group {list(group)} received different changes "
                f"({len(digests)} distinct delta digests)"))
    return out


# ------------------------------------------------------------------------------ delta vs delta


def check_pair(left: DeltaManifest, right: DeltaManifest) -> CompatibilityVerdict:
    """Decide whether two deltas could be merged with each other.

    Overlapping tensors are *not* an incompatibility: they are a conflict that needs a strategy
    (see :mod:`.conflict`). What blocks a pair is disagreement about what they are changes *to*.
    """
    reasons: list[ReasonDetail] = []
    advisories: list[str] = []

    for manifest in (left, right):
        if manifest.kind not in FUSABLE_KINDS:
            reason = (DeltaReason.RUNTIME_ONLY_VECTOR if manifest.is_runtime_only
                      else DeltaReason.UNKNOWN_QUANTIZATION if manifest.kind is DeltaKind.QUANTIZED_DIFF
                      else DeltaReason.UNSUPPORTED_KIND)
            reasons.append(ReasonDetail(reason, f"{manifest.delta_id} has kind {manifest.kind.value} "
                                                "and can never take part in a merge"))
        if not manifest.is_finite_everywhere:
            reasons.append(ReasonDetail(
                DeltaReason.NON_FINITE_STATISTICS,
                f"{manifest.delta_id}: non-finite values in {list(manifest.non_finite_tensors)}"))

    if left.base_digest != right.base_digest or left.base_id != right.base_id:
        reasons.append(ReasonDetail(
            DeltaReason.BASE_IDENTITY_MISMATCH,
            f"{left.delta_id} is a delta of {left.base_id}@{left.base_digest} but "
            f"{right.delta_id} is a delta of {right.base_id}@{right.base_digest}; "
            "there is no common ancestor to merge onto"))
    if left.architecture != right.architecture:
        reasons.append(ReasonDetail(DeltaReason.ARCHITECTURE_MISMATCH,
                                    f"{left.architecture!r} vs {right.architecture!r}"))
    if left.vocab_size != right.vocab_size:
        reasons.append(ReasonDetail(
            DeltaReason.VOCAB_MISMATCH,
            f"{left.delta_id} has vocab_size {left.vocab_size}, {right.delta_id} has "
            f"{right.vocab_size}; the embedding rows do not line up"))
    if left.tokenizer_digest != right.tokenizer_digest:
        reasons.append(ReasonDetail(
            DeltaReason.TOKENIZER_MISMATCH,
            f"{left.delta_id} and {right.delta_id} were produced with different tokenizers"))

    promoted: DType | None = None
    shared = sorted(left.tensor_names & right.tensor_names)
    for name in shared:
        a, b = left.by_name[name], right.by_name[name]
        if tuple(a.shape) != tuple(b.shape):
            reasons.append(ReasonDetail(
                DeltaReason.SHAPE_MISMATCH,
                f"{name}: {left.delta_id} has {list(a.shape)}, {right.delta_id} has {list(b.shape)}"))
            continue
        result = _dtype_verdict(reasons, advisories, left.delta_id, a.dtype, right.delta_id, b.dtype)
        if result is not None:
            promoted = result if promoted is None else merge_dtype(promoted, result)
    if shared:
        advisories.append(f"{len(shared)} tensor(s) are changed by both deltas and need a merge "
                          "strategy: " + ", ".join(shared[:8]) + ("…" if len(shared) > 8 else ""))

    return CompatibilityVerdict(left=left.delta_id, right=right.delta_id, compatible=not reasons,
                                reasons=tuple(reasons), advisories=tuple(advisories),
                                merge_dtype=promoted if not reasons else None)


# ------------------------------------------------------------------------------------- matrix


@dataclass(frozen=True)
class CompatibilityMatrix:
    """The gate artifact: every delta against the base and against every other delta."""

    base_id: str
    base_digest: str
    delta_ids: tuple[str, ...]
    base_verdicts: Mapping[str, CompatibilityVerdict] = field(hash=False)
    pair_verdicts: Mapping[tuple[str, str], CompatibilityVerdict] = field(hash=False)

    def verdict(self, left: str, right: str) -> CompatibilityVerdict:
        key = (left, right) if (left, right) in self.pair_verdicts else (right, left)
        return self.pair_verdicts[key]

    @property
    def applicable(self) -> tuple[str, ...]:
        """Deltas that may be applied to the base at all."""
        return tuple(d for d in self.delta_ids if self.base_verdicts[d].compatible)

    def mergeable_groups(self) -> tuple[tuple[str, ...], ...]:
        """Maximal sets of deltas that are pairwise compatible, greedily and deterministically.

        This is an *inventory* aid, not an optimiser: S10 chooses what to actually try.
        """
        remaining = [d for d in self.applicable]
        groups: list[tuple[str, ...]] = []
        while remaining:
            seed = remaining.pop(0)
            group = [seed]
            for other in list(remaining):
                if all(self.verdict(member, other).compatible for member in group):
                    group.append(other)
                    remaining.remove(other)
            groups.append(tuple(group))
        return tuple(groups)

    def to_dict(self) -> dict[str, Any]:
        doc = {
            "schema_version": 1,
            "base_id": self.base_id,
            "base_digest": self.base_digest,
            "delta_ids": list(self.delta_ids),
            "base_verdicts": [self.base_verdicts[d].to_dict() for d in self.delta_ids],
            "pairs": [self.pair_verdicts[k].to_dict() for k in sorted(self.pair_verdicts)],
            "applicable": list(self.applicable),
            "mergeable_groups": [list(g) for g in self.mergeable_groups()],
        }
        doc["matrix_digest"] = digest_of(doc)
        return doc


def compatibility_matrix(manifests: Sequence[DeltaManifest], base: BaseModelProfile) -> CompatibilityMatrix:
    """Build the full matrix. Every incompatible cell carries at least one named reason."""
    ordered = sorted(manifests, key=lambda m: m.delta_id)
    ids = [m.delta_id for m in ordered]
    if len(set(ids)) != len(ids):
        raise InvariantViolation("duplicate delta_id in the matrix input")
    base_verdicts = {m.delta_id: check_against_base(m, base) for m in ordered}
    pairs: dict[tuple[str, str], CompatibilityVerdict] = {}
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            pairs[(left.delta_id, right.delta_id)] = check_pair(left, right)
    return CompatibilityMatrix(base_id=base.base_id, base_digest=base.base_digest,
                               delta_ids=tuple(ids), base_verdicts=base_verdicts, pair_verdicts=pairs)


# ---------------------------------------------------------------------------------- inventory


def delta_inventory(manifests: Iterable[DeltaManifest], base: BaseModelProfile) -> dict[str, Any]:
    """The gate artifact 'delta inventory': what exists, how big it is, and whether it is usable."""
    rows: list[dict[str, Any]] = []
    for manifest in sorted(manifests, key=lambda m: m.delta_id):
        verdict = check_against_base(manifest, base)
        rows.append({
            "delta_id": manifest.delta_id,
            "delta_key": manifest.delta_key,
            "manifest_digest": manifest.digest,
            "kind": manifest.kind.value,
            "source_format": manifest.source_format,
            "quantization": manifest.quantization,
            "candidate_id": manifest.candidate_id,
            "candidate_digest": manifest.candidate_digest,
            "base_id": manifest.base_id,
            "base_digest": manifest.base_digest,
            "architecture": manifest.architecture,
            "vocab_size": manifest.vocab_size,
            "tensor_count": len(manifest.tensors),
            "element_count": sum(t.element_count for t in manifest.tensors),
            "delta_bytes": manifest.delta_bytes,
            "changed_bytes": manifest.changed_bytes,
            "stat_mode": manifest.stat_mode.value,
            "dtypes": [d.value for d in manifest.dtypes],
            "non_finite_tensors": list(manifest.non_finite_tensors),
            "applicable_to_base": verdict.compatible,
            "reasons": [r.to_dict() for r in verdict.reasons],
            "advisories": list(verdict.advisories),
        })
    doc = {"schema_version": 1, "base_id": base.base_id, "base_digest": base.base_digest,
           "base_tensor_count": len(base.tensors), "base_bytes": base.total_bytes, "deltas": rows}
    doc["inventory_digest"] = digest_of(doc)
    return doc


# --------------------------------------------------------------------------- resource estimates


@dataclass(frozen=True)
class FusionResourceEstimate:
    """Bytes needed to materialise and merge a set of deltas.

    Two figures are given because they are two different plans:

    * ``peak_bytes_materialised`` loads the base and every delta at once — the simple plan.
    * ``peak_bytes_streamed`` holds the base plus one tensor per participant plus one output
      tensor — the plan a streaming merge can run in.

    Both are *estimates* from declared metadata (``EstimateSource.ESTIMATED``), never measurements.
    No GPU exists on this host, so no measured peak is available to compare them against.
    """

    base_id: str
    delta_ids: tuple[str, ...]
    base_bytes: int
    delta_bytes: int
    output_bytes: int
    peak_bytes_materialised: int
    peak_bytes_streamed: int
    working_dtype: DType
    disk_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {"base_id": self.base_id, "delta_ids": list(self.delta_ids),
                "base_bytes": self.base_bytes, "delta_bytes": self.delta_bytes,
                "output_bytes": self.output_bytes,
                "peak_bytes_materialised": self.peak_bytes_materialised,
                "peak_bytes_streamed": self.peak_bytes_streamed,
                "working_dtype": self.working_dtype.value, "disk_bytes": self.disk_bytes,
                "estimate_source": EstimateSource.ESTIMATED.value}

    def to_request(self, request_id: str) -> ResourceRequest:
        """A host-RAM/disk request for the scheduler (S06). Fusion is host and disk heavy."""
        return ResourceRequest(request_id=request_id, workload=WorkloadClass.FUSION,
                               host_ram_bytes=self.peak_bytes_streamed, disk_bytes=self.disk_bytes,
                               estimate_source=EstimateSource.ESTIMATED)


def estimate_resources(manifests: Sequence[DeltaManifest], base: BaseModelProfile,
                       *, working_dtype: DType | None = None) -> FusionResourceEstimate:
    """Estimate the bytes a merge of ``manifests`` onto ``base`` would need."""
    ordered = sorted(manifests, key=lambda m: m.delta_id)
    if not ordered:
        raise InvariantViolation("a resource estimate needs at least one delta")
    dtype = working_dtype
    if dtype is None:
        dtype = DType.FP32
        for manifest in ordered:
            for delta in manifest.tensors:
                dtype = merge_dtype(dtype, delta.dtype)
    width = DTYPE_BYTES[dtype]

    base_bytes = base.total_bytes
    delta_bytes = sum(m.delta_bytes for m in ordered)
    output_bytes = sum(spec.element_count for spec in base.tensors.values()) * width
    # Streaming plan: the base stays on disk, one tensor per participant plus one output tensor are
    # resident. The largest tensor touched by anyone sets the bound.
    largest_elements = 0
    for manifest in ordered:
        for delta in manifest.tensors:
            largest_elements = max(largest_elements, delta.element_count)
    resident = largest_elements * width * (len(ordered) + 2)  # participants + base tensor + output
    return FusionResourceEstimate(
        base_id=base.base_id, delta_ids=tuple(m.delta_id for m in ordered),
        base_bytes=base_bytes, delta_bytes=delta_bytes, output_bytes=output_bytes,
        peak_bytes_materialised=base_bytes + delta_bytes + output_bytes,
        peak_bytes_streamed=resident,
        working_dtype=dtype, disk_bytes=delta_bytes + output_bytes)
