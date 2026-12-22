"""Restore a preserved repository from its bundle into a NEW destination (spec section 06, recovery).

Steps: refuse existing destination -> sha256 check against the recorded hash (fail closed if no hash is
known) -> ``git bundle verify`` -> bundle heads digest == manifest refs_digest -> clone from bundle ->
``git fsck --full`` -> ``checkout --detach <rev>`` -> tree snapshot digest == manifest. Works offline.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from ...ports.repository import IntegrityError, OverwriteRefused, RepositoryPort
from .git_adapter import remove_partial
from .service import read_sha_file, refs_digest, sha256_file, snapshot_bytes


def restore_bundle(
    port: RepositoryPort,
    bundle: Path,
    dest: Path,
    rev: str,
    *,
    expected_sha256: str | None = None,
    sha256_file_path: Path | None = None,
    expected_refs_digest: str | None = None,
    expected_snapshot_sha256: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    bundle, dest = Path(bundle), Path(dest)
    if os.path.lexists(dest):
        raise OverwriteRefused(f"restore destination {dest} already exists; restores go to a new destination")
    expected = []
    if expected_sha256:
        expected.append(expected_sha256)
    if sha256_file_path is not None:
        expected.append(read_sha_file(sha256_file_path))
    if not expected:
        raise IntegrityError("no expected bundle sha256 supplied; refusing unverified restore")
    if not bundle.is_file():
        raise IntegrityError(f"bundle {bundle} not found")
    actual = sha256_file(bundle)
    if any(e != actual for e in expected):
        raise IntegrityError(f"bundle sha256 mismatch: expected {sorted(set(expected))}, got {actual}")
    port.verify_bundle(bundle)
    if expected_refs_digest is not None and refs_digest(port.bundle_heads(bundle)) != expected_refs_digest:
        raise IntegrityError("bundle heads do not match recorded refs digest")
    try:
        port.clone_from_bundle(bundle, dest, rev)
        snap = None
        if expected_snapshot_sha256 is not None:
            snap = hashlib.sha256(snapshot_bytes(port.tree(dest, rev))).hexdigest()
            if snap != expected_snapshot_sha256:
                raise IntegrityError("restored tree snapshot digest differs from manifest")
    except Exception:
        if os.path.lexists(dest):
            remove_partial(dest)
        raise
    return {
        "bundle": str(bundle),
        "bundle_sha256": actual,
        "destination": str(dest),
        "commit": port.resolve_revision(dest, "HEAD"),
        "refs_digest_checked": expected_refs_digest is not None,
        "snapshot_sha256": snap,
        "fsck": "passed",
        "seconds": round(time.monotonic() - t0, 3),
    }


def restore_from_manifest(port: RepositoryPort, root: Path, repo_id: str, dest: Path) -> dict[str, Any]:
    root = Path(root)
    manifest = json.loads((root / "manifests" / "repositories" / f"{repo_id}.json").read_text(encoding="utf-8"))
    if manifest.get("status") not in {"READY", "INCOMPLETE_CLOSURE"} or not manifest.get("bundle"):
        raise IntegrityError(f"{repo_id}: manifest status {manifest.get('status')} has no restorable bundle")
    result = restore_bundle(
        port,
        root / manifest["bundle"]["path"],
        dest,
        manifest["commit"],
        expected_sha256=manifest["bundle_sha256"],
        sha256_file_path=root / manifest["bundle"]["sha256_path"],
        expected_refs_digest=manifest["refs_digest"],
        expected_snapshot_sha256=manifest["snapshot_manifest_sha256"],
    )
    result["repo_id"] = repo_id
    result["closure"] = manifest["closure"]
    return result
