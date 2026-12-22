"""Assemble a self-contained offline release directory and its ``release_manifest.json``.

What this module guarantees, and what it deliberately does not:

* Every file that ships is listed in the manifest with its SHA-256 and size, and the manifest
  carries a ``tree_digest`` over that list, so an extra, missing or modified file is detectable.
* The manifest is covered by the HMAC-SHA256 **integrity placeholder** (owner decision D-22).
  It is *not* an asymmetric signature: anyone able to verify it is also able to forge it. The
  manifest says so in its own ``integrity`` block, and ``security_checklist`` keeps the
  ``asymmetric_signature`` item ``pending`` until the owner decides.
* Archive-only research sources (the 9 refusal-direction/abliteration repositories in
  ``manifests/repositories/catalog.json``) may ship as *source only*. The packager refuses to place
  them in an installable area, refuses installer-actionable metadata inside them, records them as
  ``installable: false`` / ``importable: false`` with no entry points, and never writes an install
  or import step that references them.
* A profile may be declared supported only with recorded restore evidence, and an accelerator
  profile additionally needs host GPU evidence. Nothing here can mark a profile "verified" from
  configuration alone.
* While any catalog licence decision is still ``pending`` (owner decision D-05) the licence
  checklist is **incomplete**, the manifest's ``release_status`` is ``unreleasable`` and
  ``build_release(..., require_releasable=True)`` refuses outright.

Stdlib only: ``hashlib``, ``tarfile``, ``zipfile``, ``shutil``, ``json``.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import tarfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ...domain.canonical import digest_of
from ...domain.errors import DomainError
from ..security.integrity import (
    SIGNATURE_ALGORITHM,
    SIGNING_NOTE,
    IntegrityError,
    sha256_file,
    sign_document,
    verify_document,
)

MANIFEST_NAME = "release_manifest.json"
SCHEMA_VERSION = 1

#: Component kinds a release may contain. ``kind`` drives where a file is allowed to live.
KINDS = frozenset({
    "core_wheel", "worker_wheel", "lock", "source_bundle", "preservation_manifest",
    "archive_only_source", "notice", "sbom", "sample_model", "sample_data",
    "database_backup", "config", "doc",
})
#: Kinds an installer is allowed to act on.
INSTALLABLE_KINDS = frozenset({"core_wheel", "worker_wheel"})
#: Areas an installer reads. Nothing else may be placed there.
INSTALLABLE_AREAS = ("core/", "wheelhouse/")
#: The only area archive-only research sources may occupy.
ARCHIVE_ONLY_AREA = "sources/archive_only/"
#: Names an installer or interpreter would act on; never allowed inside the archive-only area.
INSTALLER_ACTIONABLE = (".whl", ".pth", ".egg-link", ".egg-info", ".dist-info", "entry_points.txt")

#: Security checklist items. The checklist is complete only when every item is ``pass``.
REQUIRED_SECURITY_CHECKS = (
    "offline_restore_verified",
    "manifest_integrity_recorded",
    "asymmetric_signature",
    "no_secrets_in_package",
    "archive_only_quarantined",
    "path_traversal_guarded",
    "license_decisions_recorded",
    "model_and_dataset_rights_reviewed",
)
CHECK_STATUSES = ("pass", "fail", "pending", "not_run")

APPROVED_LICENSE_STATUSES = frozenset({"approved_private_use", "approved_redistribution"})


class ReleaseError(DomainError):
    """Base class for release packaging failures."""


class ReleaseRefused(ReleaseError):
    """The release was refused before anything was written (fail closed)."""


class ReleaseIntegrityError(ReleaseError):
    """A release artefact does not match its manifest."""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass(frozen=True)
class Component:
    """One file to publish into the release tree.

    ``dest`` is the published path, relative and POSIX-style, exactly as the manifest lists it.
    """

    kind: str
    source: Path
    dest: str

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ReleaseRefused(f"unknown component kind {self.kind!r}")


@dataclass(frozen=True)
class DeclaredProfile:
    """A hardware profile the release claims to support.

    ``restore_evidence`` must reference a real restore-drill report (digest or path). A profile
    whose ``accelerator`` is not ``cpu`` additionally requires ``gpu_evidence=True``, which the
    builder only passes when ``infrastructure.build.profile.detect_gpu`` saw a device.
    """

    profile_id: str
    accelerator: str
    restore_evidence: str | None = None
    gpu_evidence: bool = False
    note: str = ""


@dataclass(frozen=True)
class UnsupportedProfile:
    profile_id: str
    reason: str


# ----------------------------------------------------------------- checklists
def license_checklist(entries: list[Any], decisions: dict[str, str] | None = None) -> dict[str, Any]:
    """Record a licence decision for *every* catalog entry; incomplete blocks the release.

    ``entries`` are ``domain.catalog.CatalogEntry`` objects (or any object exposing ``repo_id``,
    ``track``, ``observed_license`` and ``license_decision``). ``decisions`` may override a
    catalog's recorded decision with an authorised reviewer's decision keyed by ``repo_id``.
    A repository with no recorded decision at all is ``missing`` — which is worse than ``pending``
    and is reported separately, never silently merged into it.
    """
    decisions = decisions or {}
    items: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda e: e.repo_id):
        track = getattr(entry.track, "value", entry.track)
        decision = decisions.get(entry.repo_id, getattr(entry, "license_decision", None))
        items.append({
            "repo_id": entry.repo_id,
            "track": str(track),
            "observed_license": entry.observed_license,
            "decision": decision if decision else "missing",
            "redistributable": decision == "approved_redistribution",
        })
    pending = [i["repo_id"] for i in items if i["decision"] == "pending"]
    missing = [i["repo_id"] for i in items if i["decision"] == "missing"]
    blocked = [i["repo_id"] for i in items if i["decision"] == "blocked"]
    approved = [i["repo_id"] for i in items if i["decision"] in APPROVED_LICENSE_STATUSES]
    redistributable = [i["repo_id"] for i in items if i["redistributable"]]
    complete = not pending and not missing and not blocked and len(approved) == len(items)
    return {
        "complete": complete,
        "total": len(items),
        "approved": len(approved),
        "pending": pending,
        "missing": missing,
        "blocked": blocked,
        "redistributable": redistributable,
        "note": ("Every catalog entry must carry a decision from an authorised human reviewer. "
                 "While any decision is pending or missing this checklist is incomplete and the "
                 "release is unreleasable (owner decision D-05). Automation is barred from being "
                 "that reviewer, so no code path can complete this checklist."),
        "items": items,
    }


def security_checklist(checks: dict[str, str]) -> dict[str, Any]:
    """Machine-checkable security checklist over :data:`REQUIRED_SECURITY_CHECKS`.

    Each value is one of ``pass`` / ``fail`` / ``pending`` / ``not_run``. Anything missing counts
    as ``not_run``; the checklist is complete only when every item is ``pass``.
    """
    unknown = sorted(set(checks) - set(REQUIRED_SECURITY_CHECKS))
    if unknown:
        raise ReleaseRefused(f"unknown security checklist items {unknown}")
    bad = sorted(k for k, v in checks.items() if v not in CHECK_STATUSES)
    if bad:
        raise ReleaseRefused(f"security checklist items with an unknown status: {bad}")
    items = {name: checks.get(name, "not_run") for name in REQUIRED_SECURITY_CHECKS}
    outstanding = sorted(k for k, v in items.items() if v != "pass")
    return {
        "complete": not outstanding,
        "items": items,
        "outstanding": outstanding,
        "note": ("Complete means every item is 'pass'. 'asymmetric_signature' stays pending while "
                 "manifest integrity is the HMAC placeholder (owner decision D-22), so this "
                 "checklist cannot be complete today."),
    }


# ------------------------------------------------------------- path discipline
def _check_dest(dest: str, kind: str, archive_only_ids: frozenset[str]) -> str:
    if dest != dest.strip() or not dest:
        raise ReleaseRefused(f"published path {dest!r} is empty or padded")
    if dest.startswith("/") or dest.startswith("./") or "\\" in dest:
        raise ReleaseRefused(f"published path {dest!r} must be relative and POSIX-style")
    parts = PurePosixPath(dest).parts
    if any(p in ("..", ".", "") for p in parts):
        raise ReleaseRefused(f"published path {dest!r} escapes the release tree")
    if dest == MANIFEST_NAME:
        raise ReleaseRefused(f"{MANIFEST_NAME} is written by the packager and cannot be a component")
    in_installable = any(dest.startswith(a) for a in INSTALLABLE_AREAS)
    if kind in INSTALLABLE_KINDS and not in_installable:
        raise ReleaseRefused(f"{kind} must live under one of {INSTALLABLE_AREAS}, got {dest!r}")
    if kind not in INSTALLABLE_KINDS and kind != "lock" and in_installable:
        raise ReleaseRefused(f"{kind} may not live in an installable area ({dest!r})")
    if kind == "archive_only_source":
        if not dest.startswith(ARCHIVE_ONLY_AREA):
            raise ReleaseRefused(
                f"archive-only source must live under {ARCHIVE_ONLY_AREA}, got {dest!r}")
        rel = dest[len(ARCHIVE_ONLY_AREA):]
        repo_id = PurePosixPath(rel).parts[0] if rel else ""
        if repo_id not in archive_only_ids:
            raise ReleaseRefused(
                f"{dest!r} is not under a known archive-only repo_id (catalog has {len(archive_only_ids)})")
        low = dest.lower()
        if any(marker in low for marker in INSTALLER_ACTIONABLE):
            raise ReleaseRefused(
                f"installer-actionable artefact inside the archive-only area: {dest!r}; "
                "archive-only repositories ship as readable source only")
    elif dest.startswith(ARCHIVE_ONLY_AREA):
        raise ReleaseRefused(f"only archive_only_source components may live under {ARCHIVE_ONLY_AREA}: {dest!r}")
    return dest


def _check_source(source: Path) -> Path:
    source = Path(source)
    if source.is_symlink():
        raise ReleaseRefused(f"refusing to package the symlink {source} (link targets are not preserved)")
    if not source.is_file():
        raise ReleaseRefused(f"component source {source} is not a regular file")
    return source


# ------------------------------------------------------------------- profiles
def _validate_profiles(declared: list[DeclaredProfile]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for prof in declared:
        if prof.profile_id in seen:
            raise ReleaseRefused(f"profile {prof.profile_id} declared twice")
        seen.add(prof.profile_id)
        if not prof.restore_evidence:
            raise ReleaseRefused(
                f"{prof.profile_id}: a profile cannot be declared supported without restore evidence; "
                "run a restore drill on that profile first")
        if prof.accelerator != "cpu" and not prof.gpu_evidence:
            raise ReleaseRefused(
                f"{prof.profile_id}: accelerator profile '{prof.accelerator}' cannot be declared "
                "supported without host GPU evidence")
        rows.append({
            "profile_id": prof.profile_id,
            "accelerator": prof.accelerator,
            "offline_restore_verified": True,
            "restore_evidence": prof.restore_evidence,
            "gpu_evidence": prof.gpu_evidence,
            "note": prof.note,
        })
    return rows


# -------------------------------------------------------------------- the build
def build_release(
    *,
    release_id: str,
    version: str,
    out_dir: Path,
    components: list[Component],
    catalog: list[Any],
    declared_profiles: list[DeclaredProfile] | None = None,
    unsupported_profiles: list[UnsupportedProfile] | None = None,
    license_decisions: dict[str, str] | None = None,
    security_checks: dict[str, str] | None = None,
    limitations: list[str],
    recovery: dict[str, Any] | None = None,
    source_commit: str | None = None,
    key: bytes | None = None,
    require_releasable: bool = False,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Assemble ``out_dir`` from ``components`` and write ``release_manifest.json`` into it.

    ``out_dir`` must not exist: a release is immutable, a new attempt is a new directory.
    Returns the manifest document that was written.

    ``require_releasable=True`` refuses the build whenever the licence or security checklist is
    incomplete. The default is ``False`` so that an *unreleasable* package can still be built and
    drilled — but the manifest then says ``release_status: "unreleasable"`` and lists the blockers.
    """
    out_dir = Path(out_dir)
    if os.path.lexists(out_dir):
        raise ReleaseRefused(f"release directory {out_dir} already exists; a new attempt is a new directory")
    if not release_id or not version:
        raise ReleaseRefused("release_id and version are required")
    if not limitations:
        raise ReleaseRefused("a release must state its limitations explicitly; the list cannot be empty")

    archive_only_ids = frozenset(
        e.repo_id for e in catalog if str(getattr(e.track, "value", e.track)) == "archive_only")

    # --- validate everything before writing a byte (fail closed, no partial tree)
    seen_dests: set[str] = set()
    planned: list[tuple[Component, Path, str]] = []
    for comp in components:
        dest = _check_dest(comp.dest, comp.kind, archive_only_ids)
        if dest in seen_dests:
            raise ReleaseRefused(f"duplicate published path {dest!r}")
        seen_dests.add(dest)
        planned.append((comp, _check_source(comp.source), dest))
    for _comp, _src, dest in planned:
        for parent in PurePosixPath(dest).parents:
            if parent.as_posix() in seen_dests:
                raise ReleaseRefused(
                    f"published path {dest!r} is nested under the file {parent.as_posix()!r}")

    licenses = license_checklist(catalog, license_decisions)
    security = security_checklist(security_checks or {})
    profiles = _validate_profiles(declared_profiles or [])

    blockers: list[str] = []
    if not licenses["complete"]:
        blockers.append(
            f"license_checklist_incomplete: {len(licenses['pending'])} pending, "
            f"{len(licenses['missing'])} missing, {len(licenses['blocked'])} blocked "
            f"of {licenses['total']} catalog entries (owner decision D-05)")
    if not security["complete"]:
        blockers.append(f"security_checklist_incomplete: {security['outstanding']}")
    if not profiles:
        blockers.append("no_supported_profile_declared: no profile has verified offline restore evidence")
    releasable = not blockers
    if require_releasable and not releasable:
        raise ReleaseRefused("release refused: " + "; ".join(blockers))

    # --- publish
    out_dir.mkdir(parents=True)
    files: list[dict[str, Any]] = []
    for comp, src, dest in planned:
        target = out_dir / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        os.chmod(target, 0o444 if comp.kind == "archive_only_source" else 0o644)
        files.append({
            "path": dest,
            "kind": comp.kind,
            "sha256": sha256_file(target),
            "size_bytes": target.stat().st_size,
            "installable": comp.kind in INSTALLABLE_KINDS,
        })
    files.sort(key=lambda f: f["path"])

    archive_only_files = [f["path"] for f in files if f["kind"] == "archive_only_source"]
    shipped_archive_ids = sorted({
        PurePosixPath(p[len(ARCHIVE_ONLY_AREA):]).parts[0] for p in archive_only_files})

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "release_manifest",
        "release_id": release_id,
        "version": version,
        "created_at": created_at or now_iso(),
        "source_commit": source_commit,
        "release_status": "releasable" if releasable else "unreleasable",
        "release_blockers": blockers,
        "distribution": {
            "redistribution_claimed": False,
            "note": ("No redistribution right is claimed for any component. Catalog licence "
                     "decisions are pending (D-05) and the archive-only research sources include "
                     "AGPL-3.0 code, so this package is for local restore only."),
        },
        "supported_profiles": profiles,
        "unsupported_profiles": [
            {"profile_id": p.profile_id, "reason": p.reason}
            for p in sorted(unsupported_profiles or [], key=lambda p: p.profile_id)
        ],
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(f["size_bytes"] for f in files),
        "archive_only": {
            "catalog_count": len(archive_only_ids),
            "shipped_repo_ids": shipped_archive_ids,
            "file_count": len(archive_only_files),
            "area": ARCHIVE_ONLY_AREA,
            "installable": False,
            "importable": False,
            "executable": False,
            "entry_points": [],
            "import_paths": [],
            "license_decision": "pending",
            "note": ("Refusal-direction / abliteration research, preserved as readable source only. "
                     "No installer, import path, capability or worker in this package references "
                     "these trees, and no workflow here removes a model safeguard."),
        },
        "license_checklist": licenses,
        "security_checklist": security,
        "notices": [{"path": f["path"], "sha256": f["sha256"]} for f in files if f["kind"] == "notice"],
        "recovery": {
            "runbook": "docs/recovery/RUNBOOK.md",
            "rto_seconds": None,
            "rpo": None,
            "measured": False,
            **(recovery or {}),
        },
        "limitations": list(limitations),
        "integrity": {
            "algorithm": SIGNATURE_ALGORITHM,
            "is_asymmetric_signature": False,
            "publisher_identity_proven": False,
            "note": SIGNING_NOTE,
        },
    }
    manifest["tree_digest"] = digest_of(files)
    manifest["manifest_digest"] = digest_of({k: v for k, v in manifest.items() if k != "manifest_digest"})
    if key is not None:
        manifest = sign_document(manifest, key)
    else:
        manifest["signature"] = {
            "algorithm": "none",
            "key_id": "none",
            "value": "",
            "note": "UNSIGNED: no integrity key was supplied; a restore of this package cannot "
                    "detect manifest substitution and must be treated as untrusted.",
        }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    return manifest


def read_manifest(release_dir: Path) -> dict[str, Any]:
    path = Path(release_dir) / MANIFEST_NAME
    if not path.is_file():
        raise ReleaseIntegrityError(f"no {MANIFEST_NAME} in {release_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest_document(manifest: dict[str, Any], key: bytes | None = None) -> None:
    """Check the manifest's own digest and, when a key is given, its HMAC integrity cover.

    Fails closed: an unsigned manifest raises whenever a key is supplied, and a manifest whose
    body does not match ``manifest_digest`` raises whether or not a key is supplied.
    """
    body = {k: v for k, v in manifest.items() if k not in ("manifest_digest", "signature")}
    if manifest.get("manifest_digest") != digest_of(body):
        raise ReleaseIntegrityError("manifest_digest does not match the manifest body")
    if key is None:
        return
    sig = manifest.get("signature")
    if not isinstance(sig, dict) or sig.get("algorithm") != SIGNATURE_ALGORITHM:
        raise ReleaseIntegrityError(
            f"manifest is not covered by the {SIGNATURE_ALGORITHM} integrity placeholder")
    try:
        verify_document(manifest, key)
    except IntegrityError as exc:
        # Re-raised as a release error so every caller handles one exception family.
        raise ReleaseIntegrityError(str(exc)) from exc


def verify_release_tree(release_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """Compare an on-disk release tree with its manifest. Returns every issue found.

    Detects modified files, missing files and extra files that the manifest does not list.
    An empty list means the tree matches exactly.
    """
    release_dir = Path(release_dir)
    issues: list[str] = []
    listed = {f["path"]: f for f in manifest.get("files", [])}
    if digest_of(manifest.get("files", [])) != manifest.get("tree_digest"):
        issues.append("tree_digest does not match the manifest file list")
    for rel, entry in sorted(listed.items()):
        path = release_dir / rel
        if path.is_symlink():
            issues.append(f"{rel}: is a symlink in the restored tree")
            continue
        if not path.is_file():
            issues.append(f"{rel}: missing from the restored tree")
            continue
        if path.stat().st_size != entry["size_bytes"]:
            issues.append(f"{rel}: size {path.stat().st_size} != manifest {entry['size_bytes']}")
            continue
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            issues.append(f"{rel}: sha256 {actual} != manifest {entry['sha256']}")
    for dirpath, dirnames, filenames in os.walk(release_dir, followlinks=False):
        dirnames[:] = sorted(dirnames)
        for name in sorted(filenames):
            rel = (Path(dirpath) / name).relative_to(release_dir).as_posix()
            if rel == MANIFEST_NAME or rel in listed:
                continue
            issues.append(f"{rel}: present in the restored tree but not listed in the manifest")
    return issues


# ------------------------------------------------------------------ archiving
def pack_release(release_dir: Path, archive_path: Path) -> str:
    """Write a deterministic ``.tar.gz`` of ``release_dir`` and return its SHA-256.

    Member order, mtimes, ownership and modes are normalised so two builds of the same tree
    produce byte-identical archives. A ``.sha256`` sidecar is written next to the archive and,
    like every other artefact here, is never overwritten.
    """
    release_dir, archive_path = Path(release_dir), Path(archive_path)
    if os.path.lexists(archive_path):
        raise ReleaseRefused(f"refusing to overwrite the existing archive {archive_path}")
    members: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(release_dir, followlinks=False):
        dirnames[:] = sorted(dirnames)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_symlink():
                raise ReleaseRefused(f"refusing to archive the symlink {p}")
            members.append((p.relative_to(release_dir).as_posix(), p))
    members.sort()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive_path.with_name(archive_path.name + ".partial")
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for rel, path in members:
                    info = tar.gettarinfo(str(path), arcname=rel)
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mtime = 0
                    info.mode = 0o444
                    with open(path, "rb") as fh:
                        tar.addfile(info, fh)
    os.replace(tmp, archive_path)
    digest = sha256_file(archive_path)
    Path(str(archive_path) + ".sha256").write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    return digest


def _safe_members(names: list[str], label: str) -> None:
    for name in names:
        if name.startswith("/") or "\\" in name:
            raise ReleaseIntegrityError(f"{label}: absolute or windows path in archive: {name!r}")
        if any(p in ("..", "") for p in PurePosixPath(name).parts):
            raise ReleaseIntegrityError(f"{label}: path escape in archive: {name!r}")


def unpack_release(archive_path: Path, dest: Path) -> Path:
    """Extract a release archive into a new ``dest``, refusing anything but regular files.

    Symlinks, hardlinks, devices, absolute paths and ``..`` escapes are refused before extraction
    begins, so a hostile archive cannot write outside ``dest``.
    """
    archive_path, dest = Path(archive_path), Path(dest)
    if os.path.lexists(dest):
        raise ReleaseRefused(f"restore destination {dest} already exists; restores go to a new destination")
    sidecar = Path(str(archive_path) + ".sha256")
    if sidecar.is_file():
        expected = sidecar.read_text(encoding="utf-8").split()[0]
        actual = sha256_file(archive_path)
        if expected != actual:
            raise ReleaseIntegrityError(
                f"archive sha256 mismatch: sidecar {expected}, actual {actual}")
    dest.mkdir(parents=True)
    try:
        _extract(archive_path, dest)
    except BaseException:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return dest


def _extract(archive_path: Path, dest: Path) -> None:
    if archive_path.suffixes[-2:] == [".tar", ".gz"] or archive_path.suffix == ".tgz":
        with tarfile.open(archive_path, mode="r:gz") as tar:
            infos = tar.getmembers()
            _safe_members([i.name for i in infos], archive_path.name)
            for info in infos:
                if not (info.isfile() or info.isdir()):
                    raise ReleaseIntegrityError(
                        f"{archive_path.name}: archive member {info.name!r} is not a regular file or directory")
            for info in infos:
                info.uid = info.gid = 0
                info.mode = 0o755 if info.isdir() else 0o644
                tar.extract(info, dest, set_attrs=True, filter="data")
    elif archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path) as zf:
            _safe_members(zf.namelist(), archive_path.name)
            for info in zf.infolist():
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ReleaseIntegrityError(f"{archive_path.name}: symlink member {info.filename!r}")
            zf.extractall(dest)
    else:
        raise ReleaseRefused(f"unsupported archive format: {archive_path.name}")


__all__ = [
    "ARCHIVE_ONLY_AREA",
    "CHECK_STATUSES",
    "INSTALLABLE_AREAS",
    "INSTALLABLE_KINDS",
    "KINDS",
    "MANIFEST_NAME",
    "REQUIRED_SECURITY_CHECKS",
    "Component",
    "DeclaredProfile",
    "ReleaseError",
    "ReleaseIntegrityError",
    "ReleaseRefused",
    "UnsupportedProfile",
    "build_release",
    "license_checklist",
    "now_iso",
    "pack_release",
    "read_manifest",
    "security_checklist",
    "unpack_release",
    "verify_manifest_document",
    "verify_release_tree",
]
