"""Mirror / bundle / snapshot / working-copy workflow (spec section 06, stage S01).

Per repository (artifacts are never overwritten; every step writes to a ``.partial`` path first and is
renamed into place only after verification):

1. bare mirror ``archive/mirrors/<id>.git`` of refs/heads/* and refs/tags/* (ADR-002: refs/pull/* excluded)
2. ``git fsck --full``; ``rev`` = HEAD of the default branch
3. refs snapshot ``archive/snapshots/<id>/<rev>.refs.txt`` and ``refs_digest``
4. bundle ``archive/bundles/<id>/<rev>.bundle`` (``--all``), ``git bundle verify``, heads == refs, ``.sha256``
5. tree snapshot manifest ``archive/snapshots/<id>/<rev>.tree.json`` (path, mode, blob id, size)
6. working copy ``vendor/<id>`` via ``clone --shared`` (ADR-002 deviation), detached at ``rev``, origin = mirror
7. closure analysis: submodules (recorded, never fetched) and LFS pointers (git-lfs absent) -> INCOMPLETE_CLOSURE
8. license file hashes; manifest ``manifests/repositories/<id>.json`` validated against schemas/source_revision.json

Nothing from the preserved source is imported, built or executed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...domain.canonical import canonical_json
from ...domain.catalog import CatalogEntry
from ...domain.errors import NetworkDisabledError, ReasonCode
from ...ports.repository import (
    IntegrityError,
    OverwriteRefused,
    PreservationStatus,
    RefEntry,
    RepositoryError,
    RepositoryPort,
    TreeEntry,
)
from ..schema_validation import validate
from .git_adapter import remove_partial

GiB = 1024 ** 3
DEFAULT_DISK_FLOOR = 10 * GiB
MIRROR_REFSPECS = ["+refs/heads/*:refs/heads/*", "+refs/tags/*:refs/tags/*"]
WORKING_COPY_METHOD = "git clone --shared --no-checkout <mirror>; git checkout --detach <rev>"
DEVIATIONS = [
    "ADR-002: mirror fetches only refs/heads/* and refs/tags/* (refs/pull/* and other refs excluded to bound disk)",
    "ADR-002: working copy uses 'git clone --shared' (alternates onto the local mirror) instead of --no-hardlinks",
    "ADR-002: submodules are recorded but not mirrored; LFS objects are not captured (git-lfs not installed)",
    "ADR-002: manifests are hashed but not cryptographically signed (no signing key provisioned)",
]
LICENSE_RE = re.compile(r"^(licen[cs]e|copying|notice)([._-].*)?$", re.IGNORECASE)
LFS_POINTER_MAX = 1024
CLOSURE_SCOPE = "closure inspected at the pinned commit only"

# Statuses whose artifacts are considered complete (resume skips them after re-verification).
COMPLETE = {PreservationStatus.READY.value, PreservationStatus.INCOMPLETE_CLOSURE.value}


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path, chunk: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def dir_size(path: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                pass
    return total


def refs_text(refs: Iterable[RefEntry]) -> str:
    lines = sorted(r.line() for r in refs if r.refname != "HEAD")
    return "".join(line + "\n" for line in lines)


def refs_digest(refs: Iterable[RefEntry]) -> str:
    return "sha256:" + hashlib.sha256(refs_text(refs).encode("utf-8")).hexdigest()


def snapshot_bytes(entries: list[TreeEntry]) -> bytes:
    rows = [[e.path, e.mode, e.type, e.objectname, e.size] for e in sorted(entries, key=lambda e: e.path)]
    return (canonical_json(rows) + "\n").encode("utf-8")


def parse_lfs_pointer(data: bytes) -> tuple[str, int | None] | None:
    if not data.startswith(b"version https://git-lfs.github.com/spec/"):
        return None
    oid, size = None, None
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("oid "):
            oid = line[4:].strip()
        elif line.startswith("size "):
            try:
                size = int(line[5:].strip())
            except ValueError:
                size = None
    return (oid, size) if oid else None


def read_sha_file(path: Path) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    hexpart = text.split()[0] if text else ""
    if not re.fullmatch(r"[0-9a-f]{64}", hexpart):
        raise IntegrityError(f"malformed sha256 file {path}")
    return hexpart


@dataclass
class Layout:
    root: Path

    def rel(self, p: Path) -> str:
        try:
            return str(Path(p).relative_to(self.root))
        except ValueError:
            return str(p)

    def mirror(self, rid: str) -> Path:
        return self.root / "archive" / "mirrors" / f"{rid}.git"

    def mirror_partial(self, rid: str) -> Path:
        return self.root / "archive" / "mirrors" / f".partial-{rid}.git"

    def bundle_dir(self, rid: str) -> Path:
        return self.root / "archive" / "bundles" / rid

    def snapshot_dir(self, rid: str) -> Path:
        return self.root / "archive" / "snapshots" / rid

    def vendor(self, rid: str) -> Path:
        return self.root / "vendor" / rid

    def vendor_partial(self, rid: str) -> Path:
        return self.root / "vendor" / f".partial-{rid}"

    def manifest(self, rid: str) -> Path:
        return self.root / "manifests" / "repositories" / f"{rid}.json"

    @property
    def report(self) -> Path:
        return self.root / "manifests" / "repositories" / "preservation_report.json"


class PreservationService:
    def __init__(
        self,
        port: RepositoryPort,
        root: Path,
        *,
        schema: dict[str, Any],
        disk_floor_bytes: int = DEFAULT_DISK_FLOOR,
        disk_usage: Callable[[str], Any] = shutil.disk_usage,
        disk_path: str = "/",
        attempts_dir: Path | None = None,
        log: Callable[[str], None] = lambda _m: None,
    ) -> None:
        self.port = port
        self.layout = Layout(Path(root).resolve())
        self.schema = schema
        self.disk_floor = disk_floor_bytes
        self.disk_usage = disk_usage
        self.disk_path = disk_path
        self.attempts_dir = attempts_dir
        self.log = log
        self._disk_floor_hit = False

    # ---- helpers -----------------------------------------------------------
    def free_bytes(self) -> int:
        return int(self.disk_usage(self.disk_path).free)

    def _base_manifest(self, entry: CatalogEntry, former_urls: list[str]) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "repo_id": entry.repo_id,
            "track": entry.track.value,
            "source_url": entry.source_url,
            "former_urls": list(former_urls),
            "resolved_url": None,
            "resolved_url_method": "not_contacted",
            "status": PreservationStatus.BLOCKED.value,
            "reasons": [],
            "commit": None,
            "default_branch": None,
            "refs_digest": None,
            "refs_count": None,
            "refs_snapshot_path": None,
            "mirror": None,
            "bundle": None,
            "bundle_sha256": None,
            "snapshot_manifest_path": None,
            "snapshot_manifest_sha256": None,
            "working_copy": None,
            "closure": {"lfs": "unknown", "submodules": "unknown", "scope": CLOSURE_SCOPE},
            "lfs_patterns_present": None,
            "lfs_objects": [],
            "submodules": [],
            "license_decision": "pending",
            "license_file_hashes": [],
            "patch_commit": None,
            "build_status": "not_tested",
            "archived_at": None,
            "auto_update": False,
            "executed_vendored_code": False,
            "signature": None,
            "tool_versions": {},
            "deviations": list(DEVIATIONS),
        }

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        errors = validate(manifest, self.schema)
        if errors:
            raise IntegrityError(f"manifest for {manifest['repo_id']} violates schema: {errors[:5]}")
        path = self.layout.manifest(manifest["repo_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old.get("status") in COMPLETE:
                raise OverwriteRefused(f"refusing to overwrite complete manifest {path}")
            if self.attempts_dir is not None:  # keep the failed attempt record (new attempt = new record)
                self.attempts_dir.mkdir(parents=True, exist_ok=True)
                stamp = (old.get("archived_at") or now_iso()).replace(":", "")
                dest = self.attempts_dir / f"{manifest['repo_id']}.{stamp}.json"
                n = 1
                while dest.exists():
                    dest = self.attempts_dir / f"{manifest['repo_id']}.{stamp}.{n}.json"
                    n += 1
                shutil.copy2(path, dest)
        tmp = path.with_suffix(".json.partial")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def _write_once(self, path: Path, data: bytes) -> None:
        """Write ``data`` to ``path`` unless it exists; an existing differing file is an integrity error."""
        if path.exists():
            if path.read_bytes() != data:
                raise OverwriteRefused(f"{path} exists with different content")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    # ---- verification of already-preserved repos ---------------------------
    def verify_existing(self, manifest: dict[str, Any]) -> None:
        """Re-verify a complete manifest's bundle hash (resume path). Raises IntegrityError."""
        bundle = self.layout.root / manifest["bundle"]["path"]
        sha_path = self.layout.root / manifest["bundle"]["sha256_path"]
        if not bundle.is_file() or not sha_path.is_file():
            raise IntegrityError(f"{manifest['repo_id']}: bundle or sha256 file missing")
        recorded = read_sha_file(sha_path)
        actual = sha256_file(bundle)
        if not (recorded == actual == manifest["bundle_sha256"]):
            raise IntegrityError(f"{manifest['repo_id']}: bundle sha256 mismatch")
        if not self.layout.mirror(manifest["repo_id"]).is_dir():
            raise IntegrityError(f"{manifest['repo_id']}: mirror missing")
        wc = manifest.get("working_copy")
        if wc and self.port.resolve_revision(self.layout.root / wc["path"], "HEAD") != manifest["commit"]:
            raise IntegrityError(f"{manifest['repo_id']}: working copy HEAD differs from pinned commit")

    # ---- main workflow -----------------------------------------------------
    def acquire(self, entry: CatalogEntry, former_urls: list[str] | None = None) -> dict[str, Any]:
        """Preserve one repository. Returns the manifest (also written to disk)."""
        rid = entry.repo_id
        mpath = self.layout.manifest(rid)
        if mpath.exists():
            existing = json.loads(mpath.read_text(encoding="utf-8"))
            if existing.get("status") in COMPLETE:
                self.verify_existing(existing)
                self.log(f"[{rid}] already {existing['status']} and verified; skipped (resume)")
                return existing

        m = self._base_manifest(entry, former_urls or [])
        try:
            m["tool_versions"] = {"git": self.port.version()}
        except RepositoryError as exc:
            m["reasons"].append({"code": "GIT_UNAVAILABLE", "detail": str(exc)})
            return self._finish_blocked(m)

        if self._disk_floor_hit or self.free_bytes() < self.disk_floor:
            self._disk_floor_hit = True
            m["reasons"].append({"code": "DISK_FLOOR",
                                 "detail": f"free disk below floor of {self.disk_floor} bytes; not attempted"})
            self.log(f"[{rid}] BLOCKED: disk floor")
            return self._finish_blocked(m)

        partial_mirror = self.layout.mirror_partial(rid)
        try:
            self._acquire_steps(entry, m)
        except NetworkDisabledError as exc:
            m["reasons"].append({"code": "NETWORK_DISABLED", "detail": str(exc)})
        except OverwriteRefused as exc:
            m["reasons"].append({"code": "OVERWRITE_REFUSED", "detail": str(exc)})
        except IntegrityError as exc:
            m["reasons"].append({"code": ReasonCode.INTEGRITY_ERROR.value, "detail": str(exc)})
        except RepositoryError as exc:
            m["reasons"].append({"code": f"GIT_{exc.reason_code.value}", "detail": str(exc)})
        except OSError as exc:
            m["reasons"].append({"code": "OS_ERROR", "detail": repr(exc)})
        finally:
            for p in (partial_mirror, self.layout.vendor_partial(rid)):
                if os.path.lexists(p):
                    remove_partial(p)
        if m["reasons"] and m["status"] == PreservationStatus.BLOCKED.value:
            self.log(f"[{rid}] BLOCKED: {m['reasons'][-1]['detail'][:300]}")
            return self._finish_blocked(m)
        self._write_manifest(m)
        self.log(f"[{rid}] {m['status']} commit={m['commit']} bundle_sha256={m['bundle_sha256']}")
        return m

    def _finish_blocked(self, m: dict[str, Any]) -> dict[str, Any]:
        m["status"] = PreservationStatus.BLOCKED.value
        m["archived_at"] = now_iso()
        self._write_manifest(m)
        return m

    def _acquire_steps(self, entry: CatalogEntry, m: dict[str, Any]) -> None:
        rid, port, L = entry.repo_id, self.port, self.layout
        mirror = L.mirror(rid)
        mirror.parent.mkdir(parents=True, exist_ok=True)

        # 1-2. mirror (fresh or resumed) + fsck
        if mirror.exists():
            url = port.remote_url(mirror)
            if url != entry.source_url:
                raise OverwriteRefused(f"existing mirror {mirror} has origin {url!r}, expected {entry.source_url!r}")
            self.log(f"[{rid}] resuming from existing mirror (no refetch)")
            m["resolved_url_method"] = "resumed_from_existing_mirror"
            m["default_branch"] = port.default_branch(mirror)
            port.fsck(mirror)
        else:
            partial = L.mirror_partial(rid)
            if os.path.lexists(partial):
                self.log(f"[{rid}] removing stale incomplete mirror {partial}")
                remove_partial(partial)
            self.log(f"[{rid}] ls-remote {entry.source_url}")
            info = port.remote_info(entry.source_url)
            self.log(f"[{rid}] fetching heads+tags into {L.rel(partial)} (default branch {info.default_branch})")
            fetched = port.create_mirror(entry.source_url, partial, info.default_branch)
            port.fsck(partial)
            os.rename(partial, mirror)
            m["default_branch"] = info.default_branch
            red = info.resolved_url or fetched.resolved_url
            if red:
                m["resolved_url"] = red
                m["resolved_url_method"] = "git_http_redirect_observed"
            else:
                m["resolved_url"] = entry.source_url
                m["resolved_url_method"] = "git_transport_no_redirect_observed"
        if not m["default_branch"]:
            raise RepositoryError("remote advertised no default branch (empty repository?)")
        rev = port.resolve_revision(mirror, "HEAD")
        m["commit"] = rev
        m["mirror"] = {"path": L.rel(mirror), "refspecs": list(MIRROR_REFSPECS), "size_bytes": 0, "fsck": "passed"}

        # 3. refs snapshot
        refs = port.list_refs(mirror)
        m["refs_digest"] = refs_digest(refs)
        m["refs_count"] = len([r for r in refs if r.refname != "HEAD"])
        snapdir = L.snapshot_dir(rid)
        refs_path = snapdir / f"{rev}.refs.txt"
        self._write_once(refs_path, refs_text(refs).encode("utf-8"))
        m["refs_snapshot_path"] = L.rel(refs_path)

        # 4. bundle
        bdir = L.bundle_dir(rid)
        bdir.mkdir(parents=True, exist_ok=True)
        bundle = bdir / f"{rev}.bundle"
        sha_path = bdir / f"{rev}.bundle.sha256"
        if not bundle.exists():
            partial_b = bdir / f".partial-{rev}.bundle"
            if os.path.lexists(partial_b):
                remove_partial(partial_b)
            self.log(f"[{rid}] bundling {L.rel(bundle)}")
            try:
                port.create_bundle(mirror, partial_b)
                port.verify_bundle(partial_b, mirror)
                os.rename(partial_b, bundle)
            finally:
                if os.path.lexists(partial_b):
                    remove_partial(partial_b)
        port.verify_bundle(bundle, mirror)
        if refs_digest(port.bundle_heads(bundle)) != m["refs_digest"]:
            raise IntegrityError(f"bundle heads of {bundle} do not match mirror refs")
        digest = sha256_file(bundle)
        if sha_path.exists():
            if read_sha_file(sha_path) != digest:
                raise IntegrityError(f"existing {sha_path} does not match bundle")
        else:
            self._write_once(sha_path, f"{digest}  {L.rel(bundle)}\n".encode("utf-8"))
        m["bundle_sha256"] = digest
        m["bundle"] = {"path": L.rel(bundle), "sha256_path": L.rel(sha_path), "size_bytes": bundle.stat().st_size,
                       "verified": True, "heads_match_refs": True}

        # 5. tree snapshot manifest
        tree = port.tree(mirror, rev)
        snap = snapshot_bytes(tree)
        snap_path = snapdir / f"{rev}.tree.json"
        self._write_once(snap_path, snap)
        m["snapshot_manifest_path"] = L.rel(snap_path)
        m["snapshot_manifest_sha256"] = hashlib.sha256(snap).hexdigest()

        # 6. working copy
        vendor = L.vendor(rid)
        if os.path.lexists(vendor):
            head = port.resolve_revision(vendor, "HEAD")
            if head != rev:
                raise OverwriteRefused(f"existing working copy {vendor} is at {head}, expected {rev}")
            self.log(f"[{rid}] existing working copy already at {rev}")
        else:
            vendor.parent.mkdir(parents=True, exist_ok=True)
            partial_v = L.vendor_partial(rid)
            if os.path.lexists(partial_v):
                remove_partial(partial_v)
            port.clone_working_copy(mirror, partial_v, rev)
            os.rename(partial_v, vendor)
            # alternates use the absolute mirror path, so the rename does not break object access
            if port.resolve_revision(vendor, "HEAD") != rev:
                raise IntegrityError(f"working copy {vendor} HEAD mismatch after rename")
        m["working_copy"] = {"path": L.rel(vendor), "method": WORKING_COPY_METHOD, "origin": L.rel(mirror),
                             "head": rev, "size_bytes": dir_size(vendor)}

        # 7. closure + 8. licenses
        self._closure(mirror, rev, tree, m)
        self._licenses(mirror, tree, m)

        m["mirror"]["size_bytes"] = dir_size(mirror)
        m["archived_at"] = now_iso()
        m["status"] = (PreservationStatus.READY.value
                       if m["closure"]["lfs"] != "incomplete" and m["closure"]["submodules"] != "incomplete"
                       else PreservationStatus.INCOMPLETE_CLOSURE.value)

    def _closure(self, repo: Path, rev: str, tree: list[TreeEntry], m: dict[str, Any]) -> None:
        port = self.port
        by_path = {e.path: e for e in tree}
        # submodules: gitlinks + .gitmodules metadata; never fetched
        gitlinks = [e for e in tree if e.type == "commit"]
        meta: dict[str, dict[str, str]] = {}
        gm = by_path.get(".gitmodules")
        if gm is not None and gm.type == "blob":
            for key, value in port.config_blob(repo, gm.objectname):
                if key.startswith("submodule.") and key.count(".") >= 2:
                    name, _, field = key[len("submodule."):].rpartition(".")
                    meta.setdefault(name, {})[field] = value
        subs: list[dict[str, Any]] = []
        seen_paths = set()
        for e in gitlinks:
            name = next((n for n, f in meta.items() if f.get("path") == e.path), None)
            subs.append({"name": name, "path": e.path, "url": meta.get(name, {}).get("url") if name else None,
                         "commit": e.objectname, "mirrored": False})
            seen_paths.add(e.path)
        for name, f in meta.items():
            if f.get("path") and f["path"] not in seen_paths:
                subs.append({"name": name, "path": f["path"], "url": f.get("url"), "commit": None, "mirrored": False})
        m["submodules"] = sorted(subs, key=lambda s: s["path"])
        if subs:
            m["closure"]["submodules"] = "incomplete"
            m["reasons"].append({"code": "SUBMODULES_NOT_MIRRORED",
                                 "detail": f"{len(subs)} submodule(s) recorded but not fetched/mirrored"})
        else:
            m["closure"]["submodules"] = "not_applicable"

        # LFS: .gitattributes mentioning filter=lfs -> check attribute per blob -> parse pointer blobs
        attr_files = [e for e in tree if e.type == "blob" and os.path.basename(e.path) == ".gitattributes"]
        contents = port.read_blobs(repo, [e.objectname for e in attr_files])
        lfs_present = any(b"filter=lfs" in contents.get(e.objectname, b"") for e in attr_files)
        m["lfs_patterns_present"] = lfs_present
        objects: list[dict[str, Any]] = []
        if lfs_present:
            blobs = [e for e in tree if e.type == "blob"]
            attrs = port.attribute(repo, rev, "filter", [e.path for e in blobs])
            candidates = [e for e in blobs if attrs.get(e.path) == "lfs" and (e.size or 0) <= LFS_POINTER_MAX]
            data = port.read_blobs(repo, [e.objectname for e in candidates])
            for e in candidates:
                ptr = parse_lfs_pointer(data.get(e.objectname, b""))
                if ptr:
                    objects.append({"path": e.path, "oid": ptr[0], "size": ptr[1], "captured": False})
        m["lfs_objects"] = objects
        if objects:
            m["closure"]["lfs"] = "incomplete"
            m["reasons"].append({"code": "LFS_OBJECTS_NOT_CAPTURED",
                                 "detail": f"{len(objects)} LFS pointer(s) at pinned commit; git-lfs not installed"})
        else:
            m["closure"]["lfs"] = "complete" if lfs_present else "not_applicable"

    def _licenses(self, repo: Path, tree: list[TreeEntry], m: dict[str, Any]) -> None:
        files = [e for e in tree if e.type == "blob" and LICENSE_RE.match(os.path.basename(e.path))]
        data = self.port.read_blobs(repo, [e.objectname for e in files])
        m["license_file_hashes"] = [
            {"path": e.path, "sha256": hashlib.sha256(data[e.objectname]).hexdigest(), "size": len(data[e.objectname])}
            for e in sorted(files, key=lambda e: e.path)
        ]

    # ---- batch + report ----------------------------------------------------
    def acquire_all(self, entries: list[CatalogEntry], former_urls: dict[str, list[str]] | None = None) -> list[dict[str, Any]]:
        results = []
        for entry in entries:
            try:
                results.append(self.acquire(entry, (former_urls or {}).get(entry.repo_id, [])))
            except (IntegrityError, OverwriteRefused) as exc:  # existing complete artifacts failed re-verification
                self.log(f"[{entry.repo_id}] existing artifacts failed verification: {exc}")
                results.append({"repo_id": entry.repo_id, "status": PreservationStatus.BLOCKED.value,
                                "reasons": [{"code": ReasonCode.INTEGRITY_ERROR.value, "detail": str(exc)}],
                                "verification_failed": True})
            if not self._disk_floor_hit and self.free_bytes() < self.disk_floor:
                self._disk_floor_hit = True
                self.log("disk floor reached; remaining repositories will be BLOCKED")
        return results

    def build_report(self, entries: list[CatalogEntry], results: list[dict[str, Any]], *, run: dict[str, Any]) -> dict[str, Any]:
        by_id = {r["repo_id"]: r for r in results}
        rows = []
        for e in entries:
            r = by_id.get(e.repo_id)
            if r is None:
                p = self.layout.manifest(e.repo_id)
                r = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"status": "NOT_RUN", "reasons": []}
            rows.append({
                "repo_id": e.repo_id,
                "track": e.track.value,
                "status": r.get("status"),
                "commit": r.get("commit"),
                "default_branch": r.get("default_branch"),
                "resolved_url": r.get("resolved_url"),
                "refs_count": r.get("refs_count"),
                "bundle_sha256": r.get("bundle_sha256"),
                "bundle_size_bytes": (r.get("bundle") or {}).get("size_bytes"),
                "mirror_size_bytes": (r.get("mirror") or {}).get("size_bytes"),
                "working_copy_size_bytes": (r.get("working_copy") or {}).get("size_bytes"),
                "lfs_pointer_count": len(r.get("lfs_objects", [])),
                "submodule_count": len(r.get("submodules", [])),
                "license_files": len(r.get("license_file_hashes", [])),
                "reasons": r.get("reasons", []),
                "manifest": self.layout.rel(self.layout.manifest(e.repo_id)),
                "verification_failed": bool(r.get("verification_failed", False)),
            })
        counts: dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1

        def total(key: str) -> int:
            return sum(row[key] or 0 for row in rows)

        return {
            "schema_version": 1,
            "stage": "S01",
            "generated_at": now_iso(),
            "run": run,
            "catalog_size": len(entries),
            "counts": counts,
            "totals_bytes": {
                "bundles": total("bundle_size_bytes"),
                "mirrors": total("mirror_size_bytes"),
                "working_copies_apparent": total("working_copy_size_bytes"),
            },
            "repositories": rows,
        }

    def write_report(self, report: dict[str, Any]) -> Path:
        path = self.layout.report
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.partial")
        tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path
