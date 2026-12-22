"""Repository preservation adapters and workflow (stage S01, spec section 06)."""

from .git_adapter import GitSubprocessAdapter, is_local_url
from .restore import restore_bundle, restore_from_manifest
from .service import DEFAULT_DISK_FLOOR, PreservationService

__all__ = [
    "DEFAULT_DISK_FLOOR",
    "GitSubprocessAdapter",
    "PreservationService",
    "is_local_url",
    "restore_bundle",
    "restore_from_manifest",
]
