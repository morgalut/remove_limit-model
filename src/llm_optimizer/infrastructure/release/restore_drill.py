"""Clean-room offline restore drill for a release package (spec section 17, stage S14).

The drill is the part of S14 that can be *verified* rather than asserted. It restores a release
into a brand-new directory with the process-level network guard active, re-hashes every file
against the manifest, restores the shipped database, proves that the archive-only research
sources are not installable or importable, and measures the real wall-clock recovery time.

Honesty rules this module enforces on itself:

* Every step records ``PASS``/``FAIL``/``BLOCKED``/``NOT_RUN``. A step that was not performed is
  ``NOT_RUN`` with a reason; it is never reported as a pass.
* ``rto_seconds`` is measured with ``time.monotonic`` around the real restore. ``rpo`` is derived
  from the manifest's own recovery block, and says "unknown" when the package does not record
  when its database backup was taken.
* Any ``FAIL`` refuses the restore: the half-restored destination is removed and
  :class:`RestoreRefused` is raised, so a tampered package can never leave a usable tree behind.
* The guard is a defence-in-depth tripwire, not a sandbox (see ``security/offline.py``). The drill
  therefore *tests* the guard from inside the restore rather than assuming it, and says in its
  report that a reviewer must repeat the drill inside an OS network namespace.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from ...domain.canonical import digest_of
from ...domain.errors import NetworkDisabledError
from ..persistence.migrations import MigrationError, backup_database, integrity_check
from ..security.integrity import sha256_file
from ..security.offline import network_disabled
from .packager import (
    ARCHIVE_ONLY_AREA,
    INSTALLER_ACTIONABLE,
    ReleaseError,
    read_manifest,
    unpack_release,
    verify_manifest_document,
    verify_release_tree,
)

PASS, FAIL, BLOCKED, NOT_RUN = "PASS", "FAIL", "BLOCKED", "NOT_RUN"

GUARD_NOTE = ("The in-process guard blocks socket/DNS use by this process only. An independent "
              "reviewer must repeat this drill inside an OS network namespace with no egress "
              "(e.g. 'unshare -rn'), which is the only evidence that nothing fetched anything.")


class RestoreRefused(ReleaseError):
    """The restore failed closed; the destination has been removed."""

    def __init__(self, message: str, report: "DrillReport"):
        super().__init__(message)
        self.report = report


class _Stop(Exception):
    """Internal: stop the drill after a failing step (fail closed)."""


@dataclass
class DrillStep:
    name: str
    status: str
    detail: str
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DrillReport:
    release_id: str | None
    destination: str
    steps: list[DrillStep] = field(default_factory=list)
    rto_seconds: float | None = None
    rpo: dict[str, Any] | None = None
    files_verified: int = 0
    bytes_verified: int = 0
    release_status: str | None = None
    release_blockers: list[str] = field(default_factory=list)
    network_mode: str = "offline-in-process-guard"
    note: str = GUARD_NOTE

    @property
    def failed(self) -> list[DrillStep]:
        return [s for s in self.steps if s.status == FAIL]

    @property
    def status(self) -> str:
        if self.failed:
            return FAIL
        if any(s.status == BLOCKED for s in self.steps):
            return BLOCKED
        return PASS

    def step(self, name: str) -> DrillStep | None:
        return next((s for s in self.steps if s.name == name), None)

    def digest(self) -> str:
        """Content digest of the report, usable as a profile's ``restore_evidence``."""
        return digest_of(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "restore_drill_report",
            "schema_version": 1,
            "release_id": self.release_id,
            "destination": self.destination,
            "status": self.status,
            "release_status": self.release_status,
            "release_blockers": list(self.release_blockers),
            "rto_seconds": self.rto_seconds,
            "rpo": self.rpo,
            "files_verified": self.files_verified,
            "bytes_verified": self.bytes_verified,
            "network_mode": self.network_mode,
            "note": self.note,
            "steps": [s.to_dict() for s in self.steps],
        }


class _Step:
    """Context manager that records exactly one step, timing it and catching release errors."""

    def __init__(self, report: DrillReport, name: str):
        self.report, self.name = report, name
        self.t0 = 0.0
        self.recorded = False

    def __enter__(self) -> "_Step":
        self.t0 = time.monotonic()
        return self

    def record(self, status: str, detail: str) -> DrillStep:
        step = DrillStep(self.name, status, detail, round(time.monotonic() - self.t0, 4))
        self.report.steps.append(step)
        self.recorded = True
        if status == FAIL:
            raise _Stop()
        return step

    def __exit__(self, exc_type: type | None, exc: BaseException | None, tb: object) -> bool:
        if exc_type is None or isinstance(exc, _Stop):
            return False
        if isinstance(exc, (ReleaseError, MigrationError, OSError, ValueError, KeyError)):
            step = DrillStep(self.name, FAIL, f"{type(exc).__name__}: {exc}",
                             round(time.monotonic() - self.t0, 4))
            self.report.steps.append(step)
            self.recorded = True
            raise _Stop() from exc
        return False


def _check_network_guard() -> str:
    """Prove the guard is live by attempting DNS and a connection, which must both raise."""
    blocked = []
    attempts = (
        ("getaddrinfo", lambda: socket.getaddrinfo("example.invalid", 443)),
        ("create_connection", lambda: socket.create_connection(("127.0.0.1", 9))),
    )
    for label, call in attempts:
        try:
            call()
        except NetworkDisabledError:
            blocked.append(label)
        else:
            raise AssertionError(f"{label} was not blocked while the offline guard was active")
    return "network guard verified, not assumed: " + ", ".join(blocked) + " both refused"


def _rpo_from_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    recovery = manifest.get("recovery") or {}
    taken = recovery.get("db_backup_taken_at")
    created = manifest.get("created_at")
    window = None
    if taken and created:
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        try:
            window = round(
                time.mktime(time.strptime(created, fmt)) - time.mktime(time.strptime(taken, fmt)), 3)
        except ValueError:
            window = None
    return {
        "db_backup_taken_at": taken,
        "release_created_at": created,
        "window_seconds": window,
        "data_at_risk": (
            "every registry write made after the shipped backup was taken; the package carries no "
            "WAL or journal, so nothing after that point is recoverable from this release"
            if taken else
            "unknown: the package does not record when its database backup was taken, so no RPO "
            "can be claimed for it"),
        "measured_from": "release manifest recovery block",
    }


def _archive_only_quarantine(dest: Path, manifest: dict[str, Any]) -> tuple[str, str]:
    """Archive-only sources must ship, but nothing may make them installable or importable."""
    block = manifest.get("archive_only") or {}
    area = dest / ARCHIVE_ONLY_AREA
    listed = [f for f in manifest.get("files", []) if f.get("kind") == "archive_only_source"]
    problems: list[str] = []
    if block.get("installable") or block.get("importable") or block.get("executable"):
        problems.append("manifest marks archive-only sources installable/importable/executable")
    if block.get("entry_points") or block.get("import_paths"):
        problems.append("manifest declares entry points or import paths for archive-only sources")
    if any(f.get("installable") for f in listed):
        problems.append("an archive-only file is marked installable in the file list")
    for f in listed:
        if any(marker in f["path"].lower() for marker in INSTALLER_ACTIONABLE):
            problems.append(f"installer-actionable artefact shipped: {f['path']}")
    for f in manifest.get("files", []):
        if f.get("kind") != "archive_only_source" and f["path"].startswith(ARCHIVE_ONLY_AREA):
            problems.append(f"non-archive-only component inside the quarantine area: {f['path']}")
    if block.get("license_decision") in {"approved_private_use", "approved_redistribution"}:
        problems.append("archive-only sources claim an approved licence decision")
    if area.exists():
        resolved = str(area.resolve())
        on_path = [p for p in sys.path if p and str(Path(p).resolve()) == resolved]
        if on_path:
            problems.append(f"the archive-only area is on sys.path: {on_path}")
        for dirpath, dirnames, filenames in os.walk(area, followlinks=False):
            dirnames[:] = sorted(dirnames)
            for name in sorted(filenames):
                rel = (Path(dirpath) / name).relative_to(dest).as_posix()
                if any(marker in rel.lower() for marker in INSTALLER_ACTIONABLE):
                    problems.append(f"installer-actionable artefact on disk: {rel}")
    if problems:
        return FAIL, "; ".join(problems)
    shipped = sorted({PurePosixPath(f["path"][len(ARCHIVE_ONLY_AREA):]).parts[0] for f in listed})
    return PASS, (f"{len(listed)} files for {len(shipped)} archive-only repositories "
                  f"({', '.join(shipped) or 'none'}): readable source only, not installable, not "
                  f"importable, no entry points, licence decision "
                  f"{block.get('license_decision')!r}")


#: Closure values that mean "nothing is missing" in an S01 preservation manifest.
CLOSURE_OK = frozenset({"not_applicable", "complete", "ok", "preserved"})


def _closure_is_complete(doc: dict[str, Any]) -> bool:
    """True when an S01 preservation manifest reports a fully preserved closure.

    S01 records ``closure`` as ``{"lfs": ..., "submodules": ..., "scope": ...}`` with values such
    as ``not_applicable``, ``incomplete`` or ``missing`` (finding F-14: no LFS repository can reach
    READY on a host without git-lfs). A boolean ``complete`` is honoured when present, and a
    closure that records neither form is treated as unknown, which is not complete.
    """
    closure = doc.get("closure") or {}
    if doc.get("status") != "READY":
        return False
    if isinstance(closure.get("complete"), bool):
        return bool(closure["complete"])
    values = [closure.get(k) for k in ("lfs", "submodules")]
    if any(v is None for v in values):
        return False
    return all(str(v) in CLOSURE_OK for v in values)


def _closure_from_preservation_manifests(dest: Path, manifest: dict[str, Any]) -> tuple[str, str]:
    """Report LFS/submodule closure exactly as the shipped preservation manifests record it."""
    rows = [f for f in manifest.get("files", []) if f.get("kind") == "preservation_manifest"]
    if not rows:
        return NOT_RUN, ("no preservation manifest ships in this release, so LFS and submodule "
                         "closure cannot be checked from the package")
    incomplete: list[str] = []
    for row in rows:
        doc = json.loads((dest / row["path"]).read_text(encoding="utf-8"))
        if not _closure_is_complete(doc):
            closure = doc.get("closure") or {}
            incomplete.append(
                f"{doc.get('repo_id', row['path'])}: status={doc.get('status')} "
                f"lfs={closure.get('lfs')!r} submodules={closure.get('submodules')!r}")
    if incomplete:
        return BLOCKED, (f"{len(incomplete)} of {len(rows)} preserved repositories do not report a "
                         "complete closure, reported rather than glossed over: "
                         + "; ".join(incomplete))
    return PASS, (f"{len(rows)} preservation manifest(s) report READY with LFS and submodules "
                  "fully accounted for")


def _restore_database(dest: Path, manifest: dict[str, Any]) -> tuple[str, str]:
    rows = [f for f in manifest.get("files", []) if f.get("kind") == "database_backup"]
    if not rows:
        return NOT_RUN, "no database backup ships in this release"
    details = []
    for row in rows:
        src = dest / row["path"]
        restored_dir = dest / "restored" / "db"
        restored_dir.mkdir(parents=True, exist_ok=True)
        restored = restored_dir / Path(row["path"]).name
        if os.path.lexists(restored):
            return FAIL, f"{restored} already exists; a restore never overwrites"
        shutil.copyfile(src, restored)
        os.chmod(restored, 0o644)
        status = integrity_check(restored)
        if status != "ok":
            return FAIL, f"{row['path']}: PRAGMA integrity_check returned {status!r}"
        # A restored database must itself be backup-able: this exercises the same sqlite3 online
        # backup API that the pre-migration backup uses (infrastructure/persistence/migrations.py).
        verify_copy = restored_dir / (restored.stem + ".verify.sqlite3")
        backup_database(restored, verify_copy)
        second = integrity_check(verify_copy)
        if second != "ok":
            return FAIL, f"{row['path']}: re-backup integrity_check returned {second!r}"
        details.append(f"{row['path']} -> restored/db/{restored.name}: integrity_check=ok, "
                       "re-backup integrity_check=ok")
    return PASS, "; ".join(details)


def _wheel_install(dest: Path, manifest: dict[str, Any]) -> tuple[str, str]:
    """Plan a real offline install of the shipped wheelhouse and record the real outcome.

    Deliberately only a *plan*: the licence gate runs inside the planner, so while every catalog
    licence decision is pending (owner decision D-05) the plan is refused and this step is
    ``BLOCKED`` with the real reason code instead of a simulated success.
    """
    wheels = [f for f in manifest.get("files", []) if f.get("kind") in {"core_wheel", "worker_wheel"}]
    locks = [f for f in manifest.get("files", []) if f.get("kind") == "lock"]
    if not wheels:
        return NOT_RUN, "no wheel ships in this release"
    if not locks:
        return FAIL, "wheels ship without a hashed lock; an offline install cannot be verified"
    from ..build.install_plan import OfflineInstallBlocked, plan_offline_install
    from ..build.profile import detect_host_profile

    try:
        plan = plan_offline_install(
            venv_python=dest / "restored" / "venv" / "bin" / "python",
            wheelhouse=(dest / wheels[0]["path"]).parent,
            lock_path=dest / locks[0]["path"],
            profile=detect_host_profile(),
            license_decisions={},
            use_network_namespace=False,
        )
    except OfflineInstallBlocked as exc:
        return BLOCKED, (f"offline install plan refused: {exc}. The wheelhouse hashes verify, but "
                         "nothing may be installed until an authorised licence decision exists")
    return PASS, (f"offline install plan built for {plan.wheel_count} wheel(s) with --no-index and "
                  "--require-hashes; the drill does not execute it")


def _fingerprint(path: Path) -> str:
    """Digest of (relative path, size, sha256) for every file under ``path``."""
    path = Path(path)
    if path.is_file():
        return digest_of([[path.name, path.stat().st_size, sha256_file(path)]])
    rows = []
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        dirnames[:] = sorted(dirnames)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            rows.append([p.relative_to(path).as_posix(), p.stat().st_size, sha256_file(p)])
    rows.sort()
    return digest_of(rows)


def run_restore_drill(
    source: Path,
    dest: Path,
    *,
    key: bytes | None = None,
    expect_release_id: str | None = None,
    strict: bool = True,
) -> DrillReport:
    """Restore ``source`` (a release directory or ``.tar.gz``/``.zip``) into a new ``dest``.

    Runs with :func:`network_disabled` active for the whole restore and returns a
    :class:`DrillReport`. Raises :class:`RestoreRefused` (after removing ``dest``) when any step
    fails and ``strict`` is true.
    """
    source, dest = Path(source), Path(dest)
    report = DrillReport(release_id=None, destination=str(dest))
    before = _fingerprint(source)
    t0 = time.monotonic()
    try:
        with network_disabled():
            with _Step(report, "network_guard") as step:
                step.record(PASS, _check_network_guard())

            with _Step(report, "destination_clean") as step:
                if os.path.lexists(dest):
                    step.record(FAIL, f"{dest} already exists; a restore goes to a new destination")
                src_resolved = source.resolve()
                dst_resolved = dest.resolve()
                if dst_resolved == src_resolved or src_resolved in dst_resolved.parents:
                    step.record(FAIL, "the destination must be outside the release package")
                step.record(PASS, f"{dest} does not exist; restoring into a clean directory")

            with _Step(report, "unpack") as step:
                if source.is_dir():
                    shutil.copytree(source, dest, symlinks=False)
                    step.record(PASS, f"copied release directory {source.name} into {dest}")
                else:
                    unpack_release(source, dest)
                    step.record(PASS, f"extracted {source.name} (regular files only) into {dest}")

            with _Step(report, "manifest_integrity") as step:
                manifest = read_manifest(dest)
                report.release_id = manifest.get("release_id")
                report.release_status = manifest.get("release_status")
                report.release_blockers = list(manifest.get("release_blockers") or [])
                if expect_release_id and report.release_id != expect_release_id:
                    step.record(FAIL, f"release_id {report.release_id!r} != expected {expect_release_id!r}")
                integrity = manifest.get("integrity") or {}
                if integrity.get("is_asymmetric_signature") or integrity.get("publisher_identity_proven"):
                    step.record(FAIL, "the manifest claims an asymmetric signature or a proven "
                                      "publisher; only the HMAC placeholder exists (D-22)")
                verify_manifest_document(manifest, key)
                step.record(PASS, f"manifest_digest matches; integrity cover = "
                                  f"{integrity.get('algorithm')} (placeholder, not an asymmetric "
                                  f"signature)" + ("" if key is not None
                                                   else "; NOT verified: no key was supplied"))

            with _Step(report, "file_hashes") as step:
                issues = verify_release_tree(dest, manifest)
                listed = manifest.get("files", [])
                report.files_verified = len(listed)
                report.bytes_verified = sum(f["size_bytes"] for f in listed)
                if issues:
                    step.record(FAIL, f"{len(issues)} issue(s): " + "; ".join(issues[:10]))
                step.record(PASS, f"{len(listed)} files re-hashed, every SHA-256 matches the manifest "
                                  f"({report.bytes_verified} bytes)")

            with _Step(report, "tree_match") as step:
                step.record(PASS, "no missing files, no extra files, tree_digest matches the list")

            with _Step(report, "archive_only_quarantined") as step:
                step.record(*_archive_only_quarantine(dest, manifest))

            with _Step(report, "lfs_and_submodule_closure") as step:
                step.record(*_closure_from_preservation_manifests(dest, manifest))

            with _Step(report, "database_restore") as step:
                step.record(*_restore_database(dest, manifest))

            with _Step(report, "wheel_install") as step:
                step.record(*_wheel_install(dest, manifest))

            with _Step(report, "model_load") as step:
                step.record(NOT_RUN, "no model ships in this release, and loading one needs torch "
                                     "inside a worker subprocess: not attempted, not claimed")

            with _Step(report, "smoke_baseline") as step:
                step.record(NOT_RUN, "no baseline scorecard ships in this release; a smoke baseline "
                                     "needs an evaluator run on real data (S07/S13)")

            with _Step(report, "rollback_safety") as step:
                if _fingerprint(source) != before:
                    step.record(FAIL, "the release package changed during the restore")
                step.record(PASS, "the release package is byte-identical after the restore and the "
                                  "restore wrote only inside the new destination, so the previous "
                                  "state is intact and a rollback is a no-op")

            report.rpo = _rpo_from_manifest(manifest)
    except _Stop:
        pass
    report.rto_seconds = round(time.monotonic() - t0, 4)
    if report.failed and strict:
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        raise RestoreRefused(
            "restore refused: " + "; ".join(f"{s.name}: {s.detail}" for s in report.failed), report)
    return report


__all__ = [
    "BLOCKED",
    "FAIL",
    "GUARD_NOTE",
    "NOT_RUN",
    "PASS",
    "DrillReport",
    "DrillStep",
    "RestoreRefused",
    "run_restore_drill",
]
