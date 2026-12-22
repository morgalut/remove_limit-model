"""Delta manager and compatibility analyzer (stage S09).

Three concerns, one per module:

* :mod:`.delta_manifest` — produce and verify delta metadata by streaming values it never keeps.
* :mod:`.compatibility`  — decide what may be applied or merged, and estimate what it would cost.
* :mod:`.conflict`       — describe, advisorily, where two deltas disagree.

No merging happens here and no merging backend is implemented: S09 says whether a fusion may be
attempted, S10 performs it with an existing engine. Core stays stdlib-only (ADR-001, ADR-008).
"""

from .compatibility import (
    CompatibilityMatrix,
    CompatibilityVerdict,
    FusionResourceEstimate,
    check_against_base,
    check_pair,
    compatibility_matrix,
    delta_inventory,
    estimate_resources,
)
from .conflict import ConflictReport, TensorOverlap, conflict_document, conflict_report, conflict_reports
from .delta_manifest import (
    apply_delta,
    build_delta_manifest,
    delta_kind_for_source,
    load_manifest_document,
    manifest_document,
    reconstruct_all,
    tensor_delta_from_values,
    tensor_digest,
    validate_manifest_document,
    verify_reconstruction,
)

__all__ = [
    "CompatibilityMatrix", "CompatibilityVerdict", "ConflictReport", "FusionResourceEstimate",
    "TensorOverlap", "apply_delta", "build_delta_manifest", "check_against_base", "check_pair",
    "compatibility_matrix", "conflict_document", "conflict_report", "conflict_reports",
    "delta_inventory", "delta_kind_for_source", "estimate_resources", "load_manifest_document",
    "manifest_document", "reconstruct_all", "tensor_delta_from_values", "tensor_digest",
    "validate_manifest_document", "verify_reconstruction",
]
