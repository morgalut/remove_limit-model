"""Offline release packaging and disaster-recovery drills (spec section 17, stage S14).

Core stays stdlib-only: packaging uses ``zipfile``/``tarfile``/``hashlib`` and nothing else.

Nothing in this package signs anything in the cryptographic sense. Manifests are covered by the
HMAC-SHA256 *integrity placeholder* from ``infrastructure.security.integrity`` (owner decision D-22):
it proves possession of a local key, not the identity of a publisher. Every manifest written here
records that distinction in its ``integrity`` block.
"""

from .packager import (
    ARCHIVE_ONLY_AREA,
    INSTALLABLE_AREAS,
    INSTALLABLE_KINDS,
    KINDS,
    REQUIRED_SECURITY_CHECKS,
    Component,
    DeclaredProfile,
    ReleaseError,
    ReleaseIntegrityError,
    ReleaseRefused,
    build_release,
    license_checklist,
    pack_release,
    read_manifest,
    security_checklist,
    unpack_release,
    verify_manifest_document,
    verify_release_tree,
)
from .restore_drill import DrillReport, DrillStep, RestoreRefused, run_restore_drill

__all__ = [
    "ARCHIVE_ONLY_AREA",
    "INSTALLABLE_AREAS",
    "INSTALLABLE_KINDS",
    "KINDS",
    "REQUIRED_SECURITY_CHECKS",
    "Component",
    "DeclaredProfile",
    "DrillReport",
    "DrillStep",
    "ReleaseError",
    "ReleaseIntegrityError",
    "ReleaseRefused",
    "RestoreRefused",
    "build_release",
    "license_checklist",
    "pack_release",
    "read_manifest",
    "run_restore_drill",
    "security_checklist",
    "unpack_release",
    "verify_manifest_document",
    "verify_release_tree",
]
