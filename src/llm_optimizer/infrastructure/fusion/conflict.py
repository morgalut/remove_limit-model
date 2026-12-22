"""Conflict analysis between deltas (stage S09).

Two deltas of the same base either touch different tensors or the same ones. Disjoint changes can be
applied together without anyone deciding anything; overlapping changes cannot — someone has to choose
a strategy (average, weighted sum, task-arithmetic, pick-one), and that choice belongs to S10.

Everything this module produces is **advisory**, as the specification requires. An overlap statistic
is a description of a risk, not a gate: it never marks a pair incompatible (that is
:mod:`.compatibility`'s job and it uses declared structure, not magnitudes) and it never selects a
strategy. The numbers exist so that a human or S10 can see *where* and *how much* two candidates
disagree before a merge is attempted.

The magnitudes come from manifest metadata only — L2 norms, max absolute values and sparsity — so a
report can be produced without loading a single tensor. The cost of that is real and stated: without
the values there is no direction information, so the report cannot tell a pair of changes that
reinforce each other from a pair that cancel out.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from ...domain.canonical import digest_of
from ...domain.delta import DeltaManifest, DeltaReason, DTYPE_BYTES, StatMode, TensorDelta
from ...domain.errors import InvariantViolation

#: Above this share of co-modified magnitude a pair is flagged as needing an explicit strategy.
#: Advisory only: nothing refuses a merge because of it.
DEFAULT_OVERLAP_ADVISORY_THRESHOLD = 0.0


@dataclass(frozen=True)
class TensorOverlap:
    """One tensor that both deltas change, with the magnitudes each contributes."""

    name: str
    left_l2: float
    right_l2: float
    left_sparsity: float
    right_sparsity: float
    element_count: int
    nbytes: int
    identical: bool          # both deltas recorded the same delta digest: the same change twice
    estimated: bool          # at least one side's statistics are sampled, not exhaustive

    @property
    def magnitude_ratio(self) -> float:
        """``min/max`` of the two L2 norms: 1.0 when both sides change the tensor equally hard."""
        hi = max(self.left_l2, self.right_l2)
        if hi == 0.0:
            return 0.0
        return min(self.left_l2, self.right_l2) / hi

    @property
    def combined_l2_upper_bound(self) -> float:
        """Triangle-inequality bound on the merged change. Direction is unknown from metadata."""
        return self.left_l2 + self.right_l2

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "left_l2": self.left_l2, "right_l2": self.right_l2,
                "left_sparsity": self.left_sparsity, "right_sparsity": self.right_sparsity,
                "element_count": self.element_count, "nbytes": self.nbytes,
                "identical": self.identical, "estimated": self.estimated,
                "magnitude_ratio": self.magnitude_ratio,
                "combined_l2_upper_bound": self.combined_l2_upper_bound}


@dataclass(frozen=True)
class ConflictReport:
    """Where two deltas overlap and how much. Advisory: it decides nothing.

    ``disjoint`` is the only structural fact here — it is true when the two deltas change no tensor
    in common, which is the one case where a merge needs no strategy decision at all.
    """

    left: str
    right: str
    shared: tuple[str, ...]
    left_only: tuple[str, ...]
    right_only: tuple[str, ...]
    overlaps: tuple[TensorOverlap, ...]
    advisory: bool = True

    def __post_init__(self) -> None:
        if not self.advisory:
            raise InvariantViolation("conflict statistics are advisory by specification")
        if tuple(sorted(self.shared)) != tuple(self.shared):
            raise InvariantViolation("shared tensors must be sorted")
        if {o.name for o in self.overlaps} != set(self.shared):
            raise InvariantViolation("every shared tensor needs an overlap record")

    @property
    def disjoint(self) -> bool:
        return not self.shared

    @property
    def strategy_required(self) -> bool:
        """True when a merge of these two must choose how to combine co-modified tensors."""
        return bool(self.shared)

    @property
    def jaccard(self) -> float:
        union = len(self.shared) + len(self.left_only) + len(self.right_only)
        return 0.0 if union == 0 else len(self.shared) / union

    @property
    def overlap_bytes(self) -> int:
        return sum(o.nbytes for o in self.overlaps)

    @property
    def identical_tensors(self) -> tuple[str, ...]:
        """Tensors where both deltas recorded byte-identical changes (likely the same training run)."""
        return tuple(o.name for o in self.overlaps if o.identical)

    @property
    def estimated(self) -> bool:
        """True when any statistic in the report is sampled rather than exhaustive."""
        return any(o.estimated for o in self.overlaps)

    @property
    def severity(self) -> str:
        """A coarse, advisory label. Never consumed as a gate."""
        if self.disjoint:
            return "none"
        if self.identical_tensors and len(self.identical_tensors) == len(self.shared):
            return "duplicate"
        heavy = [o for o in self.overlaps if o.magnitude_ratio >= 0.5]
        return "high" if len(heavy) * 2 >= len(self.shared) else "moderate"

    def to_dict(self) -> dict[str, Any]:
        return {"left": self.left, "right": self.right, "advisory": True,
                "disjoint": self.disjoint, "strategy_required": self.strategy_required,
                "shared": list(self.shared), "left_only": list(self.left_only),
                "right_only": list(self.right_only), "jaccard": self.jaccard,
                "overlap_bytes": self.overlap_bytes, "severity": self.severity,
                "identical_tensors": list(self.identical_tensors), "estimated": self.estimated,
                "overlaps": [o.to_dict() for o in self.overlaps]}


def _overlap(name: str, left: TensorDelta, right: TensorDelta) -> TensorOverlap:
    if tuple(left.shape) != tuple(right.shape):
        # Shape disagreement is a compatibility failure, not a conflict statistic; refuse to
        # publish a magnitude comparison between tensors that are not the same tensor.
        from ...domain.delta import reject

        raise reject(DeltaReason.SHAPE_MISMATCH,
                     f"{name}: {list(left.shape)} vs {list(right.shape)} cannot be compared")
    return TensorOverlap(
        name=name, left_l2=left.l2_norm, right_l2=right.l2_norm,
        left_sparsity=left.sparsity, right_sparsity=right.sparsity,
        element_count=left.element_count,
        nbytes=left.element_count * DTYPE_BYTES[left.dtype],
        identical=left.delta_digest == right.delta_digest,
        estimated=(left.stat_mode is StatMode.SAMPLED or right.stat_mode is StatMode.SAMPLED),
    )


def conflict_report(left: DeltaManifest, right: DeltaManifest) -> ConflictReport:
    """Compare which tensors two deltas modify. Pure metadata; no tensor is read."""
    if left.delta_id == right.delta_id:
        raise InvariantViolation("a delta does not conflict with itself")
    shared = sorted(left.tensor_names & right.tensor_names)
    left_by, right_by = left.by_name, right.by_name
    return ConflictReport(
        left=left.delta_id, right=right.delta_id, shared=tuple(shared),
        left_only=tuple(sorted(left.tensor_names - right.tensor_names)),
        right_only=tuple(sorted(right.tensor_names - left.tensor_names)),
        overlaps=tuple(_overlap(n, left_by[n], right_by[n]) for n in shared),
    )


def conflict_reports(manifests: Sequence[DeltaManifest]) -> tuple[ConflictReport, ...]:
    """Every unordered pair, in a deterministic order."""
    ordered = sorted(manifests, key=lambda m: m.delta_id)
    out: list[ConflictReport] = []
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            out.append(conflict_report(left, right))
    return tuple(out)


def conflict_document(manifests: Iterable[DeltaManifest]) -> dict[str, Any]:
    """The gate artifact 'conflict report', over a whole set of deltas."""
    ordered = sorted(manifests, key=lambda m: m.delta_id)
    reports = conflict_reports(ordered)
    doc = {
        "schema_version": 1,
        "advisory": True,
        "advisory_note": ("Overlap statistics describe risk; they never block a merge and never "
                          "choose a strategy. Magnitudes come from manifest metadata, so no "
                          "direction information is available (spec section 12)."),
        "delta_ids": [m.delta_id for m in ordered],
        "disjoint_pairs": [[r.left, r.right] for r in reports if r.disjoint],
        "conflicting_pairs": [[r.left, r.right] for r in reports if r.strategy_required],
        "reports": [r.to_dict() for r in reports],
    }
    doc["conflict_digest"] = digest_of(doc)
    return doc
