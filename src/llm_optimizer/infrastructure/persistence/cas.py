"""Immutable content-addressed storage (spec sections 05, 13; ADR-004/005).

Layout under ``root``::

    tmp/                      staging (orphans removed by reconciliation)
    cas/<aa>/<hex>/           published objects: manifest.json + data/<relative paths>
    quarantine/<hex>.<ts>.<n> objects that failed verification (moved, never deleted)

Publish protocol: copy+hash into tmp -> write canonical manifest -> fsync files and dirs ->
chmod read-only -> atomic ``os.rename`` into cas/ -> fsync parent. The artifact digest is
``digest_of(manifest)`` where the manifest lists ``{path,size,sha256}`` of every file.
The database must reference an object only after ``import_path`` returned (publish complete).
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from ...domain.artifacts import ArtifactKind
from ...domain.canonical import canonical_json, is_digest
from ...domain.errors import InvariantViolation
from ...domain.model_artifact import ArtifactManifest, FileEntry, IntegrityError, UnsafeImportError, validate_relpath
from ...ports.artifact import StoredObject

CHUNK = 1024 * 1024
FILE_MODE = 0o444
DIR_MODE = 0o555
MANIFEST_NAME = "manifest.json"
DATA_DIR = "data"

# Formats that execute code on load (pickle-based). Rejected unless allow_pickle=True (spec 05).
PICKLE_SUFFIXES = frozenset({".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".joblib"})

FaultHook = Callable[[str, Path], None]


@dataclass(frozen=True)
class ImportLimits:
    max_files: int = 100_000
    max_file_bytes: int = 512 * 1024**3
    max_total_bytes: int = 2 * 1024**4


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _make_writable_tree(path: Path) -> None:
    """Restore owner write permission so a staging/quarantine tree can be moved or removed."""
    if path.is_symlink() or not path.exists():
        return
    if path.is_dir():
        os.chmod(path, 0o700)
        for dirpath, dirnames, _ in os.walk(path):
            for d in dirnames:
                p = os.path.join(dirpath, d)
                if not os.path.islink(p):
                    os.chmod(p, 0o700)


def _force_rmtree(path: Path) -> None:
    _make_writable_tree(path)
    shutil.rmtree(path, ignore_errors=False)


def _looks_like_pickle(path: str) -> bool:
    """Detect raw pickle streams and torch zip checkpoints (which embed data.pkl)."""
    with open(path, "rb") as fh:
        head = fh.read(4)
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return True
    if head[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(path) as zf:
                return any(n.endswith(".pkl") for n in zf.namelist())
        except zipfile.BadZipFile:
            return False
    return False


class ContentAddressedStore:
    """Filesystem CAS adapter implementing ``ports.artifact.ArtifactStorePort``."""

    def __init__(self, root: Path | str, *, limits: ImportLimits | None = None, allow_pickle: bool = False,
                 sniff_bin_for_pickle: bool = True, fault_hook: FaultHook | None = None) -> None:
        self.root = Path(root)
        self.tmp_dir = self.root / "tmp"
        self.cas_dir = self.root / "cas"
        self.quarantine_dir = self.root / "quarantine"
        self.limits = limits or ImportLimits()
        self.allow_pickle = allow_pickle
        self.sniff_bin_for_pickle = sniff_bin_for_pickle
        self.fault_hook = fault_hook
        for d in (self.tmp_dir, self.cas_dir, self.quarantine_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def object_path(self, digest: str) -> Path:
        if not is_digest(digest):
            raise InvariantViolation(f"not a sha256 digest: {digest!r}")
        hexpart = digest.split(":", 1)[1]
        return self.cas_dir / hexpart[:2] / hexpart

    def exists(self, digest: str) -> bool:
        return self.object_path(digest).is_dir()

    def list_digests(self) -> list[str]:
        out: list[str] = []
        for shard in sorted(self.cas_dir.iterdir()):
            if not shard.is_dir() or len(shard.name) != 2:
                continue
            for obj in sorted(shard.iterdir()):
                if obj.is_dir() and obj.name[:2] == shard.name and is_digest("sha256:" + obj.name):
                    out.append("sha256:" + obj.name)
        return out

    def _fault(self, point: str, path: Path) -> None:
        if self.fault_hook is not None:
            self.fault_hook(point, path)

    # ------------------------------------------------------------------ import
    def _collect(self, source: Path, files: Iterable[str] | None) -> list[tuple[str, str]]:
        """Return [(relpath, real_path_to_read)] after all security checks."""
        try:
            st = os.lstat(source)
        except FileNotFoundError:
            raise UnsafeImportError("source_missing", str(source)) from None
        if stat.S_ISLNK(st.st_mode):
            raise UnsafeImportError("source_is_symlink", str(source))
        if stat.S_ISREG(st.st_mode):
            if files is not None:
                raise UnsafeImportError("files_filter_requires_directory", str(source))
            return [(validate_relpath(source.name), str(source))]
        if not stat.S_ISDIR(st.st_mode):
            raise UnsafeImportError("special_file", str(source))

        root_real = os.path.realpath(source)
        members: list[tuple[str, str]] = []

        def classify(rel: str) -> None:
            validate_relpath(rel)
            path = os.path.join(source, *rel.split("/"))
            try:
                lst = os.lstat(path)
            except FileNotFoundError:
                raise UnsafeImportError("member_missing", rel) from None
            real = os.path.realpath(path)
            if not (real == root_real or real.startswith(root_real + os.sep)):
                raise UnsafeImportError("symlink_escapes_root", rel)
            if stat.S_ISLNK(lst.st_mode):
                tst = os.stat(real)
                if stat.S_ISDIR(tst.st_mode):
                    raise UnsafeImportError("symlink_to_directory", rel)
                if not stat.S_ISREG(tst.st_mode):
                    raise UnsafeImportError("special_file", rel)
            elif stat.S_ISDIR(lst.st_mode):
                raise UnsafeImportError("not_a_regular_file", rel)
            elif not stat.S_ISREG(lst.st_mode):
                raise UnsafeImportError("special_file", rel)
            members.append((rel, real))

        if files is not None:
            for rel in files:
                classify(rel)
        else:
            for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
                reldir = os.path.relpath(dirpath, source)
                for name in sorted(dirnames):
                    p = os.path.join(dirpath, name)
                    if os.path.islink(p):
                        # Validate (escape check) then refuse: directory symlinks can loop/alias.
                        rel = name if reldir == "." else f"{reldir}/{name}"
                        classify(rel)
                for name in sorted(filenames):
                    rel = name if reldir == "." else f"{reldir}/{name}"
                    classify(rel.replace(os.sep, "/"))
        if not members:
            raise UnsafeImportError("empty_source", str(source))
        if len(members) > self.limits.max_files:
            raise UnsafeImportError("too_many_files", str(source))
        rels = [m[0] for m in members]
        if len(set(rels)) != len(rels):
            raise UnsafeImportError("duplicate_member", str(source))
        total = 0
        for rel, real in members:
            self._check_pickle(rel, real)
            size = os.stat(real).st_size
            if size > self.limits.max_file_bytes:
                raise UnsafeImportError("file_too_large", rel)
            total += size
            if total > self.limits.max_total_bytes:
                raise UnsafeImportError("artifact_too_large", rel)
        return members

    def _check_pickle(self, rel: str, real: str) -> None:
        if self.allow_pickle:
            return
        suffix = os.path.splitext(rel)[1].lower()
        if suffix in PICKLE_SUFFIXES:
            raise UnsafeImportError("pickle_not_allowed (code-executing format; use safetensors)", rel)
        if self.sniff_bin_for_pickle and suffix == ".bin" and _looks_like_pickle(real):
            raise UnsafeImportError("pickle_not_allowed (.bin contains a pickle stream)", rel)

    def _copy_hash(self, real: str, dest: Path, rel: str) -> FileEntry:
        h = hashlib.sha256()
        size = 0
        src_fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(src_fd).st_mode):
                raise UnsafeImportError("special_file", rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dst_fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                while True:
                    chunk = os.read(src_fd, CHUNK)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > self.limits.max_file_bytes:
                        raise UnsafeImportError("file_too_large", rel)
                    h.update(chunk)
                    view = memoryview(chunk)
                    while view:
                        n = os.write(dst_fd, view)
                        view = view[n:]
                os.fsync(dst_fd)
            finally:
                os.close(dst_fd)
        finally:
            os.close(src_fd)
        return FileEntry(path=rel, size=size, sha256=h.hexdigest())

    def import_path(self, source: Path | str, kind: ArtifactKind, *, files: Iterable[str] | None = None) -> StoredObject:
        """Import a file or directory tree. Never modifies ``source``. Idempotent per content digest."""
        source = Path(source)
        members = self._collect(source, files)
        staging = Path(tempfile.mkdtemp(prefix="import-", dir=self.tmp_dir))
        try:
            data = staging / DATA_DIR
            data.mkdir()
            entries = [self._copy_hash(real, data.joinpath(*rel.split("/")), rel) for rel, real in members]
            total = sum(e.size for e in entries)
            if total > self.limits.max_total_bytes:
                raise UnsafeImportError("artifact_too_large", str(source))
            manifest = ArtifactManifest.build(kind, entries)
            digest = manifest.digest
            mfd = os.open(staging / MANIFEST_NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(mfd, canonical_json(manifest.to_dict()).encode("utf-8"))
                os.fsync(mfd)
            finally:
                os.close(mfd)
            # Read-only content, then fsync directories bottom-up.
            for dirpath, dirnames, filenames in os.walk(staging, topdown=False):
                for f in filenames:
                    os.chmod(os.path.join(dirpath, f), FILE_MODE)
                if Path(dirpath) != staging:
                    _fsync_dir(Path(dirpath))
                    os.chmod(dirpath, DIR_MODE)
            _fsync_dir(staging)
            self._fault("staged", staging)

            final = self.object_path(digest)
            if final.exists():
                try:
                    existing = self.verify(digest)
                    return StoredObject(digest=digest, manifest=existing, path=final, created=False)
                except IntegrityError:
                    pass  # corrupt copy was quarantined; publish the fresh one below
            final.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.rename(staging, final)  # atomic publish (same filesystem)
            except OSError as exc:
                if exc.errno in (errno.ENOTEMPTY, errno.EEXIST):  # lost a concurrent duplicate race
                    return StoredObject(digest=digest, manifest=self.verify(digest), path=final, created=False)
                raise
            os.chmod(final, DIR_MODE)
            _fsync_dir(final.parent)
            _fsync_dir(self.cas_dir)
            self._fault("published", final)
            return StoredObject(digest=digest, manifest=manifest, path=final, created=True)
        finally:
            if staging.exists():
                _force_rmtree(staging)

    # ------------------------------------------------------------------ verify / quarantine
    def read_manifest(self, digest: str) -> ArtifactManifest:
        path = self.object_path(digest) / MANIFEST_NAME
        return ArtifactManifest.from_dict(json.loads(path.read_bytes().decode("utf-8")))

    def _problems(self, digest: str) -> list[str]:
        obj = self.object_path(digest)
        try:
            raw = (obj / MANIFEST_NAME).read_bytes()
            manifest = ArtifactManifest.from_dict(json.loads(raw.decode("utf-8")))
        except Exception as exc:  # unreadable/invalid manifest is corruption
            return [f"manifest unreadable: {exc!r}"]
        problems: list[str] = []
        if manifest.digest != digest:
            problems.append("manifest digest mismatch")
        if canonical_json(manifest.to_dict()).encode("utf-8") != raw:
            problems.append("manifest is not canonical")
        top = sorted(os.listdir(obj))
        if top != sorted([MANIFEST_NAME, DATA_DIR]):
            problems.append(f"unexpected top-level entries {top}")
        data = obj / DATA_DIR
        found: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(data, followlinks=False):
            for name in dirnames + filenames:
                p = os.path.join(dirpath, name)
                rel = os.path.relpath(p, data).replace(os.sep, "/")
                mode = os.lstat(p).st_mode
                if stat.S_ISLNK(mode) or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    problems.append(f"non-regular entry {rel}")
                elif stat.S_ISREG(mode):
                    found.add(rel)
        expected = {f.path for f in manifest.files}
        if found != expected:
            problems.append(f"file set mismatch: missing={sorted(expected - found)} extra={sorted(found - expected)}")
        for f in manifest.files:
            p = data.joinpath(*f.path.split("/"))
            if f.path not in found:
                continue
            h = hashlib.sha256()
            size = 0
            with open(p, "rb") as fh:
                while chunk := fh.read(CHUNK):
                    size += len(chunk)
                    h.update(chunk)
            if size != f.size or h.hexdigest() != f.sha256:
                problems.append(f"content mismatch {f.path}")
        return problems

    def verify(self, digest: str, *, quarantine: bool = True) -> ArtifactManifest:
        """Re-hash every file. On mismatch, move the object to quarantine and raise IntegrityError."""
        obj = self.object_path(digest)
        if not obj.is_dir():
            raise IntegrityError(f"CAS object missing for {digest}", digest=digest)
        problems = self._problems(digest)
        if problems:
            dest = self.quarantine(digest) if quarantine else None
            raise IntegrityError(f"INTEGRITY_ERROR {digest}: {'; '.join(problems)}", digest=digest,
                                 quarantined_to=str(dest) if dest else None)
        return self.read_manifest(digest)

    def quarantine(self, digest: str) -> Path:
        obj = self.object_path(digest)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        n = 0
        while True:
            dest = self.quarantine_dir / f"{obj.name}.{stamp}.{n}"
            if not dest.exists():
                break
            n += 1
        os.chmod(obj, 0o700)  # renaming a directory across parents needs write on it ('..' entry)
        try:
            os.rename(obj, dest)
        except OSError:
            os.chmod(obj, DIR_MODE)
            raise
        os.chmod(dest, DIR_MODE)
        _fsync_dir(obj.parent)
        _fsync_dir(self.quarantine_dir)
        return dest

    # ------------------------------------------------------------------ reconciliation
    def cleanup_tmp(self, *, older_than_seconds: float = 0.0) -> list[str]:
        """Remove orphaned staging dirs (crash before publish). Never touches cas/."""
        removed: list[str] = []
        now = time.time()
        for entry in sorted(self.tmp_dir.iterdir()):
            try:
                age = now - entry.lstat().st_mtime
            except FileNotFoundError:
                continue
            if age < older_than_seconds:
                continue
            if entry.is_dir() and not entry.is_symlink():
                _force_rmtree(entry)
            else:
                entry.unlink()
            removed.append(entry.name)
        return removed
