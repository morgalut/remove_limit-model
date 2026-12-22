"""S14 recovery tests: build a real release, then restore it into a clean, network-disabled tree.

Test IDs are declared in docs/stages/S14/test_ids.json and mapped in
configs/requirements/traceability.json ("s14_tests", merged by the stage lead).

Everything here is real: real files, real SHA-256 digests, a real SQLite database restored with the
sqlite3 online backup API, a real tar.gz round trip, and a measured wall-clock restore time. The
only things that are fixtures are the *contents* of the shipped files; no network is touched, no
vendored code is executed, and nothing claims a result it did not observe.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.canonical import digest_of
from llm_optimizer.domain.catalog import load_catalog
from llm_optimizer.domain.errors import NetworkDisabledError
from llm_optimizer.infrastructure.build.profile import CPU_PROFILE_ID, detect_gpu
from llm_optimizer.infrastructure.persistence.migrations import backup_database, integrity_check
from llm_optimizer.infrastructure.release import (
    ARCHIVE_ONLY_AREA,
    REQUIRED_SECURITY_CHECKS,
    Component,
    DeclaredProfile,
    ReleaseIntegrityError,
    ReleaseRefused,
    RestoreRefused,
    build_release,
    license_checklist,
    pack_release,
    read_manifest,
    run_restore_drill,
    security_checklist,
    unpack_release,
    verify_manifest_document,
    verify_release_tree,
)
from llm_optimizer.infrastructure.release.packager import MANIFEST_NAME, UnsupportedProfile
from llm_optimizer.infrastructure.schema_validation import load_schema, validate
from llm_optimizer.infrastructure.security.integrity import generate_key_file, load_key, sign_document

from tests.offline.s02_fixtures import DIST_NAME, build_wheel, sha256_of

CATALOG_PATH = ROOT / "manifests" / "repositories" / "catalog.json"
WHEELHOUSE = f"wheelhouse/{CPU_PROFILE_ID}"
ARCHIVE_ONLY_REPO = "p-e-w__heretic"  # AGPL-3.0, archive_only, licence decision pending

LIMITATIONS = [
    "No repository has been preserved through the S01 service, so this package ships no mirrors or "
    "bundles for the 42 catalog repositories.",
    "Manifest integrity is the HMAC-SHA256 placeholder, not an asymmetric signature (D-22).",
    "Every catalog licence decision is pending (D-05), so nothing in this package may be installed, "
    "executed or redistributed.",
    "No GPU profile is validated on this host: no /dev/nvidia* node and no nvidia-smi.",
    "No model, dataset or benchmark baseline ships, so model load and smoke baseline are NOT_RUN.",
]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_database(path: Path) -> str:
    """Create a small real SQLite database and return the ISO timestamp of the backup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("CREATE TABLE artifact (id TEXT PRIMARY KEY, digest TEXT NOT NULL)")
        conn.executemany("INSERT INTO artifact VALUES (?, ?)",
                         [(f"a{i}", f"sha256:{i:064d}") for i in range(32)])
        conn.commit()
    finally:
        conn.close()
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ReleaseFixture(unittest.TestCase):
    """Shared fixture: a staging tree of real files plus a catalog and an integrity key."""

    maxDiff = None

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s14-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._cleanup)
        self.staging = self.tmp / "staging"
        self.staging.mkdir()
        self.catalog = load_catalog(CATALOG_PATH)
        self.key = load_key(generate_key_file(self.tmp / "release.key"))

        # A real wheel and a matching hashed lock (built offline with stdlib zipfile).
        self.wheel = build_wheel(self.staging / "wheels")
        self.lock = _write(self.staging / "core.txt",
                           f"{DIST_NAME}==1.0.0 \\\n    --hash=sha256:{sha256_of(self.wheel)}\n")
        self.notice = _write(self.staging / "NOTICE.txt",
                             "Third-party notices: observed licences only, no decision recorded.\n")
        # A preservation manifest that honestly reports incomplete closure (S01 finding F-14).
        self.preservation = _write(
            self.staging / "preservation.json",
            json.dumps({"repo_id": "fixture__repo", "status": "INCOMPLETE_CLOSURE",
                        "closure": {"lfs": "missing", "submodules": "not_applicable",
                                    "scope": "closure inspected at the pinned commit only"}},
                       indent=2) + "\n")
        self.preservation_ready = _write(
            self.staging / "preservation_ready.json",
            json.dumps({"repo_id": "ready__repo", "status": "READY",
                        "closure": {"lfs": "not_applicable", "submodules": "not_applicable",
                                    "scope": "closure inspected at the pinned commit only"}},
                       indent=2) + "\n")
        self.archive_readme = _write(self.staging / "archive_readme.md",
                                     "# Archive-only research source (preserved, never executed)\n")
        self.archive_license = _write(self.staging / "archive_license.txt", "GNU AFFERO GPL v3\n")
        self.db = self.tmp / "registry.sqlite3"
        self.db_taken_at = _make_database(self.db)
        self.db_backup = self.staging / "registry.backup.sqlite3"
        backup_database(self.db, self.db_backup)
        self.runbook = ROOT / "docs" / "recovery" / "RUNBOOK.md"

    def _cleanup(self) -> None:
        for dirpath, dirnames, filenames in os.walk(self.tmp):
            for name in dirnames + filenames:
                try:
                    os.chmod(Path(dirpath) / name, 0o700)
                except OSError:
                    pass
        self._tmp.cleanup()

    # ------------------------------------------------------------- components
    def components(self, *, extra: list[Component] | None = None) -> list[Component]:
        comps = [
            Component("core_wheel", self.wheel, f"{WHEELHOUSE}/{self.wheel.name}"),
            Component("lock", self.lock, "wheelhouse/locks/core.txt"),
            Component("notice", self.notice, "notices/third_party_notices.txt"),
            Component("preservation_manifest", self.preservation,
                      "sources/manifests/fixture__repo.json"),
            Component("archive_only_source", self.archive_readme,
                      f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/README.md"),
            Component("archive_only_source", self.archive_license,
                      f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/LICENSE"),
            Component("database_backup", self.db_backup, "db/registry.sqlite3"),
            Component("config", CATALOG_PATH, "config/catalog.json"),
        ]
        if self.runbook.is_file():
            comps.append(Component("doc", self.runbook, "docs/RUNBOOK.md"))
        return comps + list(extra or [])

    def build(self, name: str = "r1", **overrides) -> tuple[Path, dict]:
        out = self.tmp / "releases" / name
        kwargs: dict = {
            "release_id": "llm-optimizer-0.0.1-fixture",
            "version": "0.0.1",
            "out_dir": out,
            "components": self.components(),
            "catalog": self.catalog,
            "limitations": LIMITATIONS,
            "key": self.key,
            "recovery": {"db_backup_taken_at": self.db_taken_at,
                         "rpo": "every registry write after db_backup_taken_at"},
        }
        kwargs.update(overrides)
        manifest = build_release(**kwargs)
        return Path(kwargs["out_dir"]), manifest

    def cpu_profile(self, evidence: str) -> DeclaredProfile:
        return DeclaredProfile(profile_id=CPU_PROFILE_ID, accelerator="cpu",
                               restore_evidence=evidence,
                               note="Offline restore drilled on this host; candidate profile only.")

    def drill(self, source: Path, name: str = "restore", **kwargs):
        return run_restore_drill(source, self.tmp / name, key=self.key, **kwargs)


class S14_T01_ReleaseManifest(ReleaseFixture):
    """[S14-T01] The release manifest lists every file with its SHA-256, validates against its
    schema, labels its integrity cover as the HMAC placeholder rather than a signature, and the
    packager refuses path escapes, duplicates, symlinks and reserved names before writing a byte."""

    def test_every_file_is_listed_with_its_real_sha256(self) -> None:
        release, manifest = self.build()
        on_disk = sorted(
            p.relative_to(release).as_posix()
            for p in release.rglob("*") if p.is_file() and p.name != MANIFEST_NAME)
        self.assertEqual(sorted(f["path"] for f in manifest["files"]), on_disk)
        self.assertEqual(manifest["file_count"], len(on_disk))
        for entry in manifest["files"]:
            data = (release / entry["path"]).read_bytes()
            self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest(),
                             f"{entry['path']} hash must be the real file hash")
            self.assertEqual(entry["size_bytes"], len(data))
        self.assertEqual(manifest["total_bytes"], sum(f["size_bytes"] for f in manifest["files"]))

    def test_manifest_validates_against_its_schema(self) -> None:
        _release, manifest = self.build()
        schema = load_schema(ROOT / "schemas", "release_manifest")
        self.assertEqual(validate(manifest, schema), [])

    def test_manifest_digest_and_integrity_cover_verify(self) -> None:
        release, manifest = self.build()
        verify_manifest_document(manifest, self.key)
        self.assertEqual(manifest["tree_digest"], digest_of(manifest["files"]))
        self.assertEqual(read_manifest(release), manifest)

    def test_integrity_is_labelled_a_placeholder_not_a_signature(self) -> None:
        _release, manifest = self.build()
        self.assertEqual(manifest["integrity"]["algorithm"], "hmac-sha256")
        self.assertFalse(manifest["integrity"]["is_asymmetric_signature"])
        self.assertFalse(manifest["integrity"]["publisher_identity_proven"])
        self.assertIn("not an asymmetric signature", manifest["integrity"]["note"])
        self.assertIn("asymmetric_signature", manifest["security_checklist"]["outstanding"])

    def test_an_unsigned_release_says_so(self) -> None:
        _release, manifest = self.build(key=None)
        self.assertEqual(manifest["signature"]["algorithm"], "none")
        self.assertIn("UNSIGNED", manifest["signature"]["note"])
        with self.assertRaises(ReleaseIntegrityError):
            verify_manifest_document(manifest, self.key)

    def test_path_escapes_and_reserved_names_are_refused(self) -> None:
        bad = ["../escape.txt", "/abs.txt", "a/../../b.txt", "./rel.txt", "win\\path.txt",
               MANIFEST_NAME, ""]
        for i, dest in enumerate(bad):
            with self.subTest(dest=dest), self.assertRaises(ReleaseRefused):
                self.build(name=f"bad-{i}", components=[Component("doc", self.notice, dest)])

    def test_duplicate_and_nested_published_paths_are_refused(self) -> None:
        with self.assertRaises(ReleaseRefused):
            self.build(name="dup", components=[Component("doc", self.notice, "docs/a.txt"),
                                               Component("notice", self.notice, "docs/a.txt")])
        with self.assertRaises(ReleaseRefused):
            self.build(name="nested", components=[Component("doc", self.notice, "docs/a.txt"),
                                                  Component("doc", self.notice, "docs/a.txt/b.txt")])

    def test_symlinks_and_missing_sources_are_refused(self) -> None:
        link = self.tmp / "link.txt"
        link.symlink_to(self.notice)
        with self.assertRaises(ReleaseRefused):
            self.build(name="link", components=[Component("doc", link, "docs/link.txt")])
        with self.assertRaises(ReleaseRefused):
            self.build(name="gone", components=[Component("doc", self.tmp / "nope", "docs/x.txt")])

    def test_a_refused_build_writes_nothing(self) -> None:
        out = self.tmp / "releases" / "refused"
        with self.assertRaises(ReleaseRefused):
            self.build(name="refused", out_dir=out,
                       components=[Component("doc", self.notice, "../escape.txt")])
        self.assertFalse(out.exists(), "a refused build must leave no partial tree")

    def test_a_release_directory_is_never_overwritten(self) -> None:
        release, _ = self.build()
        with self.assertRaises(ReleaseRefused):
            self.build(name="r1", out_dir=release)

    def test_limitations_cannot_be_empty(self) -> None:
        with self.assertRaises(ReleaseRefused):
            self.build(name="nolimits", limitations=[])

    def test_an_installable_kind_must_live_in_an_installable_area(self) -> None:
        with self.assertRaises(ReleaseRefused):
            self.build(name="wheel-elsewhere",
                       components=[Component("core_wheel", self.wheel, f"docs/{self.wheel.name}")])
        with self.assertRaises(ReleaseRefused):
            self.build(name="doc-in-wheelhouse",
                       components=[Component("doc", self.notice, f"{WHEELHOUSE}/README.md")])

    def test_the_archive_is_deterministic_and_hashed(self) -> None:
        release, manifest = self.build()
        first = pack_release(release, self.tmp / "a" / "release.tar.gz")
        second = pack_release(release, self.tmp / "b" / "release.tar.gz")
        self.assertEqual(first, second, "two packs of the same tree must be byte-identical")
        sidecar = (self.tmp / "a" / "release.tar.gz.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(sidecar, first)
        with self.assertRaises(ReleaseRefused):
            pack_release(release, self.tmp / "a" / "release.tar.gz")
        unpacked = unpack_release(self.tmp / "a" / "release.tar.gz", self.tmp / "unpacked")
        self.assertEqual(verify_release_tree(unpacked, manifest), [])


class S14_T02_OfflineRestoreDrill(ReleaseFixture):
    """[S14-T02] A clean offline restore runs with the network guard proven live, re-hashes every
    file, restores the shipped database with PRAGMA integrity_check, measures a real RTO and states
    the RPO, and leaves the release package and the previous state untouched."""

    def test_restore_from_a_directory_verifies_every_file(self) -> None:
        release, manifest = self.build()
        report = self.drill(release)
        self.assertEqual(report.status, "BLOCKED", report.to_dict())
        self.assertEqual([s.name for s in report.failed], [])
        self.assertEqual(report.files_verified, manifest["file_count"])
        self.assertEqual(report.bytes_verified, manifest["total_bytes"])
        self.assertEqual(report.step("file_hashes").status, "PASS")
        self.assertEqual(report.step("tree_match").status, "PASS")
        self.assertEqual(verify_release_tree(release, manifest), [])

    def test_restore_from_an_archive_round_trips(self) -> None:
        release, manifest = self.build()
        archive = self.tmp / "dist" / "release.tar.gz"
        pack_release(release, archive)
        report = self.drill(archive, name="restore-archive")
        self.assertEqual([s.name for s in report.failed], [])
        self.assertEqual(report.files_verified, manifest["file_count"])
        restored = Path(report.destination)
        present = sorted(p.relative_to(restored).as_posix() for p in restored.rglob("*")
                         if p.is_file() and not p.relative_to(restored).as_posix().startswith("restored/"))
        self.assertEqual(present, sorted([MANIFEST_NAME] + [f["path"] for f in manifest["files"]]))

    def test_the_network_guard_is_verified_not_assumed(self) -> None:
        release, _ = self.build()
        report = self.drill(release)
        guard = report.step("network_guard")
        self.assertEqual(guard.status, "PASS")
        self.assertIn("getaddrinfo", guard.detail)
        self.assertIn("create_connection", guard.detail)
        self.assertEqual(report.network_mode, "offline-in-process-guard")
        self.assertIn("network namespace", report.note)

    def test_the_guard_really_blocks_this_process(self) -> None:
        """The same guard the drill runs under must raise for ordinary socket use."""
        from llm_optimizer.infrastructure.security.offline import network_disabled

        with network_disabled():
            with self.assertRaises(NetworkDisabledError):
                import socket

                socket.getaddrinfo("pypi.org", 443)

    def test_the_database_is_really_restored_and_checked(self) -> None:
        release, _ = self.build()
        report = self.drill(release)
        step = report.step("database_restore")
        self.assertEqual(step.status, "PASS", step.detail)
        self.assertIn("integrity_check=ok", step.detail)
        restored = Path(report.destination) / "restored" / "db" / "registry.sqlite3"
        self.assertTrue(restored.is_file())
        self.assertEqual(integrity_check(restored), "ok")
        conn = sqlite3.connect(f"file:{restored}?mode=ro", uri=True)
        try:
            self.assertEqual(conn.execute("SELECT count(*) FROM artifact").fetchone()[0], 32)
        finally:
            conn.close()

    def test_rto_is_measured_and_rpo_is_stated(self) -> None:
        release, manifest = self.build()
        t0 = time.monotonic()
        report = self.drill(release)
        elapsed = time.monotonic() - t0
        self.assertIsNotNone(report.rto_seconds)
        self.assertGreater(report.rto_seconds, 0.0)
        self.assertLessEqual(report.rto_seconds, elapsed + 0.5)
        self.assertEqual(report.rpo["db_backup_taken_at"], manifest["recovery"]["db_backup_taken_at"])
        self.assertIsNotNone(report.rpo["window_seconds"])
        self.assertIn("after the shipped backup was taken", report.rpo["data_at_risk"])

    def test_rpo_is_unknown_when_the_package_does_not_record_a_backup_time(self) -> None:
        release, _ = self.build(name="no-rpo", recovery={})
        report = self.drill(release, name="restore-no-rpo")
        self.assertIsNone(report.rpo["db_backup_taken_at"])
        self.assertIsNone(report.rpo["window_seconds"])
        self.assertIn("unknown", report.rpo["data_at_risk"])

    def test_steps_that_were_not_performed_are_not_passes(self) -> None:
        release, _ = self.build()
        report = self.drill(release)
        self.assertEqual(report.step("model_load").status, "NOT_RUN")
        self.assertEqual(report.step("smoke_baseline").status, "NOT_RUN")
        self.assertEqual(report.step("lfs_and_submodule_closure").status, "BLOCKED")
        self.assertIn("INCOMPLETE_CLOSURE", report.step("lfs_and_submodule_closure").detail)
        self.assertEqual(report.step("wheel_install").status, "BLOCKED")
        self.assertIn("LICENSE_BLOCKED", report.step("wheel_install").detail)
        self.assertEqual(report.step("rollback_safety").status, "PASS")

    def test_the_drill_runs_with_no_egress_in_a_network_namespace(self) -> None:
        """The reviewer-grade offline check: the same drill inside an OS network namespace.

        The in-process guard is a tripwire, not a sandbox, so this runs the shipped script under
        ``unshare -rn`` as a real subprocess. Skipped (not passed) where namespaces are unavailable.
        """
        import shutil as _shutil
        import subprocess
        import sys

        from llm_optimizer.infrastructure.build.install_plan import network_namespace_available

        if not network_namespace_available() or _shutil.which("unshare") is None:
            self.skipTest("no unprivileged network namespace available on this host")
        release, manifest = self.build(name="ns")
        archive = self.tmp / "ns" / "release.tar.gz"
        pack_release(release, archive)
        report_path = self.tmp / "ns-drill.json"
        script = ROOT / "scripts" / "release" / "build_release.py"
        proc = subprocess.run(
            ["unshare", "-rn", sys.executable, str(script), "drill",
             "--source", str(archive), "--dest", str(self.tmp / "ns-restore"),
             "--key", str(self.tmp / "release.key"), "--report", str(report_path)],
            capture_output=True, text=True, timeout=300, cwd=str(ROOT))
        self.assertIn(proc.returncode, (0, 4), f"drill failed: {proc.stdout}\n{proc.stderr}")
        doc = json.loads(report_path.read_text(encoding="utf-8"))
        steps = {s["name"]: s["status"] for s in doc["steps"]}
        self.assertEqual(steps["file_hashes"], "PASS")
        self.assertEqual(steps["network_guard"], "PASS")
        self.assertEqual(steps["database_restore"], "PASS")
        self.assertEqual(doc["files_verified"], manifest["file_count"])
        self.assertEqual(doc["release_status"], "unreleasable")

    def test_a_fully_preserved_closure_is_reported_as_a_pass(self) -> None:
        """The closure step reads the real S01 manifest shape, not a boolean this stage invented."""
        components = [c for c in self.components() if c.kind != "preservation_manifest"]
        components.append(Component("preservation_manifest", self.preservation_ready,
                                    "sources/manifests/ready__repo.json"))
        release, _ = self.build(name="ready-closure", components=components)
        report = self.drill(release, name="restore-ready-closure")
        step = report.step("lfs_and_submodule_closure")
        self.assertEqual(step.status, "PASS", step.detail)
        self.assertIn("fully accounted for", step.detail)

    def test_restoring_twice_into_the_same_destination_is_refused(self) -> None:
        release, _ = self.build()
        self.drill(release)
        with self.assertRaises(RestoreRefused) as ctx:
            self.drill(release)
        self.assertEqual([s.name for s in ctx.exception.report.failed], ["destination_clean"])

    def test_a_restore_without_a_key_does_not_claim_verification(self) -> None:
        release, _ = self.build()
        report = run_restore_drill(release, self.tmp / "nokey", key=None)
        self.assertIn("NOT verified", report.step("manifest_integrity").detail)

    def test_the_report_is_serialisable_evidence(self) -> None:
        release, _ = self.build()
        report = self.drill(release)
        doc = report.to_dict()
        json.dumps(doc)  # must be plain JSON
        self.assertEqual(doc["kind"], "restore_drill_report")
        self.assertEqual({s["name"] for s in doc["steps"]},
                         {"network_guard", "destination_clean", "unpack", "manifest_integrity",
                          "file_hashes", "tree_match", "archive_only_quarantined",
                          "lfs_and_submodule_closure", "database_restore", "wheel_install",
                          "model_load", "smoke_baseline", "rollback_safety"})
        self.assertTrue(report.digest().startswith("sha256:"))


class S14_T03_TamperDetection(ReleaseFixture):
    """[S14-T03] A restore fails closed on a modified file, a missing file, an extra file not in
    the manifest, a manifest whose integrity cover does not verify, a manifest forged with another
    key, and an archive containing a symlink; a refused restore leaves no usable tree."""

    def _expect_refusal(self, release: Path, name: str) -> RestoreRefused:
        with self.assertRaises(RestoreRefused) as ctx:
            self.drill(release, name=name)
        self.assertFalse((self.tmp / name).exists(),
                         "a refused restore must not leave a half-restored tree behind")
        return ctx.exception

    def test_a_modified_file_of_the_same_size_is_detected(self) -> None:
        release, _ = self.build()
        target = release / "notices" / "third_party_notices.txt"
        os.chmod(target, 0o644)
        target.write_bytes(b"X" * target.stat().st_size)  # same length: only the hash can catch it
        exc = self._expect_refusal(release, "t-modified")
        self.assertEqual([s.name for s in exc.report.failed], ["file_hashes"])
        self.assertIn("sha256", exc.report.failed[0].detail)

    def test_a_truncated_file_is_detected(self) -> None:
        release, _ = self.build()
        target = release / "db" / "registry.sqlite3"
        os.chmod(target, 0o644)
        with open(target, "r+b") as fh:
            fh.truncate(16)
        exc = self._expect_refusal(release, "t-truncated")
        self.assertEqual([s.name for s in exc.report.failed], ["file_hashes"])
        self.assertIn("size", exc.report.failed[0].detail)

    def test_a_missing_file_is_detected(self) -> None:
        release, _ = self.build()
        (release / "db" / "registry.sqlite3").unlink()
        exc = self._expect_refusal(release, "t-missing")
        self.assertIn("missing from the restored tree", exc.report.failed[0].detail)

    def test_an_extra_file_not_in_the_manifest_is_detected(self) -> None:
        release, _ = self.build()
        _write(release / "notices" / "surprise.txt", "not in the manifest\n")
        exc = self._expect_refusal(release, "t-extra")
        self.assertIn("not listed in the manifest", exc.report.failed[0].detail)

    def test_a_manifest_whose_cover_does_not_verify_is_detected(self) -> None:
        """Forge the file list and recompute manifest_digest: only the HMAC can catch this."""
        release, manifest = self.build()
        manifest["files"][0]["sha256"] = "0" * 64
        manifest["tree_digest"] = digest_of(manifest["files"])
        body = {k: v for k, v in manifest.items() if k not in ("manifest_digest", "signature")}
        manifest["manifest_digest"] = digest_of(body)
        (release / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True),
                                             encoding="utf-8")
        exc = self._expect_refusal(release, "t-forged")
        self.assertEqual([s.name for s in exc.report.failed], ["manifest_integrity"])
        self.assertIn("signature mismatch", exc.report.failed[0].detail)

    def test_a_manifest_signed_with_another_key_is_detected(self) -> None:
        release, manifest = self.build()
        other = load_key(generate_key_file(self.tmp / "attacker.key"))
        (release / MANIFEST_NAME).write_text(
            json.dumps(sign_document(manifest, other), indent=2, sort_keys=True), encoding="utf-8")
        exc = self._expect_refusal(release, "t-otherkey")
        self.assertEqual([s.name for s in exc.report.failed], ["manifest_integrity"])
        self.assertIn("key_id", exc.report.failed[0].detail)

    def test_an_edited_manifest_field_breaks_its_own_digest(self) -> None:
        release, manifest = self.build()
        manifest["version"] = "9.9.9"
        (release / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True),
                                             encoding="utf-8")
        exc = self._expect_refusal(release, "t-edited")
        self.assertEqual([s.name for s in exc.report.failed], ["manifest_integrity"])

    def test_a_manifest_claiming_a_real_signature_is_refused(self) -> None:
        release, manifest = self.build()
        manifest["integrity"]["is_asymmetric_signature"] = True
        body = {k: v for k, v in manifest.items() if k not in ("manifest_digest", "signature")}
        manifest["manifest_digest"] = digest_of(body)
        (release / MANIFEST_NAME).write_text(
            json.dumps(sign_document(manifest, self.key), indent=2, sort_keys=True), encoding="utf-8")
        exc = self._expect_refusal(release, "t-claim")
        self.assertEqual([s.name for s in exc.report.failed], ["manifest_integrity"])
        self.assertIn("asymmetric", exc.report.failed[0].detail)

    def test_a_missing_manifest_is_detected(self) -> None:
        release, _ = self.build()
        (release / MANIFEST_NAME).unlink()
        exc = self._expect_refusal(release, "t-nomanifest")
        self.assertEqual([s.name for s in exc.report.failed], ["manifest_integrity"])

    def test_a_tampered_archive_fails_its_sidecar_hash(self) -> None:
        release, _ = self.build()
        archive = self.tmp / "dist" / "release.tar.gz"
        pack_release(release, archive)
        with open(archive, "r+b") as fh:
            fh.seek(0, os.SEEK_END)
            fh.write(b"\x00")
        with self.assertRaises(RestoreRefused) as ctx:
            self.drill(archive, name="t-archive")
        self.assertEqual([s.name for s in ctx.exception.report.failed], ["unpack"])
        self.assertIn("sha256 mismatch", ctx.exception.report.failed[0].detail)

    def test_an_archive_with_a_symlink_member_is_refused(self) -> None:
        import tarfile

        evil = self.tmp / "evil.tar.gz"
        with tarfile.open(evil, "w:gz") as tar:
            info = tarfile.TarInfo("escape")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
        with self.assertRaises(ReleaseIntegrityError):
            unpack_release(evil, self.tmp / "evil-out")

    def test_an_archive_with_a_path_escape_is_refused(self) -> None:
        import tarfile

        evil = self.tmp / "escape.tar.gz"
        with tarfile.open(evil, "w:gz") as tar:
            payload = self.notice
            tar.add(payload, arcname="../outside.txt")
        with self.assertRaises(ReleaseIntegrityError):
            unpack_release(evil, self.tmp / "escape-out")


class S14_T04_SupportedProfiles(ReleaseFixture):
    """[S14-T04] Only a profile with recorded offline-restore evidence may be declared supported;
    a GPU profile cannot be declared on a host with no GPU evidence; unsupported profiles ship with
    a reason, and this host can honestly declare the CPU profile only."""

    def test_this_host_has_no_gpu_evidence(self) -> None:
        gpu = detect_gpu()
        if gpu["gpu_detected"]:
            self.skipTest(f"this host reports GPU evidence {gpu}; the recorded claim "
                          "'no GPU profile is validated here' would have to be re-measured")
        self.assertEqual(gpu["nvidia_device_nodes"], [])
        self.assertFalse(gpu["nvidia_smi_on_path"])
        self.assertFalse(gpu["rocm_kfd_node"])

    def test_a_profile_without_restore_evidence_is_refused(self) -> None:
        with self.assertRaises(ReleaseRefused) as ctx:
            self.build(name="noev", declared_profiles=[
                DeclaredProfile(profile_id=CPU_PROFILE_ID, accelerator="cpu", restore_evidence=None)])
        self.assertIn("restore evidence", str(ctx.exception))

    def test_a_gpu_profile_cannot_be_declared_without_gpu_evidence(self) -> None:
        for accelerator in ("cuda", "rocm", "metal"):
            with self.subTest(accelerator=accelerator), self.assertRaises(ReleaseRefused) as ctx:
                self.build(name=f"gpu-{accelerator}", declared_profiles=[
                    DeclaredProfile(profile_id=f"linux-x86_64-py312-{accelerator}",
                                    accelerator=accelerator, restore_evidence="sha256:" + "0" * 64,
                                    gpu_evidence=False)])
            self.assertIn("without host GPU evidence", str(ctx.exception))

    def test_the_cpu_profile_is_declared_only_after_a_real_drill(self) -> None:
        provisional, manifest = self.build(name="provisional")
        self.assertEqual(manifest["supported_profiles"], [])
        self.assertTrue(any(b.startswith("no_supported_profile_declared")
                            for b in manifest["release_blockers"]))
        report = self.drill(provisional, name="drill-for-evidence")
        self.assertEqual([s.name for s in report.failed], [])

        _final, final_manifest = self.build(
            name="final",
            declared_profiles=[self.cpu_profile(report.digest())],
            unsupported_profiles=[
                UnsupportedProfile("linux-x86_64-py312-cuda", "no GPU evidence on this host"),
                UnsupportedProfile("linux-x86_64-py312-rocm", "no GPU evidence on this host"),
            ],
            recovery={"db_backup_taken_at": self.db_taken_at, "rto_seconds": report.rto_seconds,
                      "measured": True, "drill_report": report.digest()})
        self.assertEqual([p["profile_id"] for p in final_manifest["supported_profiles"]],
                         [CPU_PROFILE_ID])
        self.assertEqual(final_manifest["supported_profiles"][0]["restore_evidence"],
                         report.digest())
        self.assertTrue(final_manifest["supported_profiles"][0]["offline_restore_verified"])
        self.assertFalse(final_manifest["supported_profiles"][0]["gpu_evidence"])
        self.assertEqual([p["profile_id"] for p in final_manifest["unsupported_profiles"]],
                         ["linux-x86_64-py312-cuda", "linux-x86_64-py312-rocm"])
        self.assertEqual(final_manifest["recovery"]["rto_seconds"], report.rto_seconds)
        self.assertTrue(final_manifest["recovery"]["measured"])

    def test_a_profile_cannot_be_declared_twice(self) -> None:
        ev = "sha256:" + "1" * 64
        with self.assertRaises(ReleaseRefused):
            self.build(name="twice",
                       declared_profiles=[self.cpu_profile(ev), self.cpu_profile(ev)])

    def test_the_shipped_profile_matrix_still_claims_no_gpu_support(self) -> None:
        matrix = json.loads((ROOT / "configs/profiles/profiles.json").read_text(encoding="utf-8"))
        for row in matrix["profiles"]:
            if row["profile"]["accelerator"] in {"cuda", "rocm", "metal"}:
                self.assertNotEqual(row["status"], "candidate",
                                    f"{row['profile']['profile_id']} must not be a candidate here")
        self.assertNotIn("verified", matrix["statuses"])


class S14_T05_ArchiveOnlyIsPreservedNotEnabled(ReleaseFixture):
    """[S14-T05] Archive-only research sources ship as readable source, and nothing in the release
    makes them installable, importable or executable: no entry point, no installer-actionable
    artefact, not on sys.path, licence decision still pending, and the quarantine area is the only
    place they may live."""

    def test_the_catalog_still_has_nine_non_executable_archive_only_repositories(self) -> None:
        archive_only = [e for e in self.catalog if e.track.value == "archive_only"]
        self.assertEqual(len(archive_only), 9)
        for entry in archive_only:
            self.assertFalse(entry.executable)
            self.assertEqual(entry.license_decision, "pending")

    def test_archive_only_sources_ship_but_are_not_installable(self) -> None:
        release, manifest = self.build()
        rows = [f for f in manifest["files"] if f["kind"] == "archive_only_source"]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertFalse(row["installable"])
            self.assertTrue(row["path"].startswith(ARCHIVE_ONLY_AREA))
            self.assertTrue((release / row["path"]).is_file())
        block = manifest["archive_only"]
        self.assertEqual(block["catalog_count"], 9)
        self.assertEqual(block["shipped_repo_ids"], [ARCHIVE_ONLY_REPO])
        self.assertFalse(block["installable"])
        self.assertFalse(block["importable"])
        self.assertFalse(block["executable"])
        self.assertEqual(block["entry_points"], [])
        self.assertEqual(block["import_paths"], [])
        self.assertEqual(block["license_decision"], "pending")

    def test_no_installable_component_references_the_quarantine_area(self) -> None:
        _release, manifest = self.build()
        for row in manifest["files"]:
            if row["installable"]:
                self.assertFalse(row["path"].startswith(ARCHIVE_ONLY_AREA))
        lock_text = (self.lock).read_text(encoding="utf-8")
        self.assertNotIn(ARCHIVE_ONLY_AREA, lock_text)
        self.assertNotIn("heretic", lock_text.lower())

    def test_the_restored_area_is_not_on_sys_path_and_has_no_entry_points(self) -> None:
        import sys

        release, _ = self.build()
        report = self.drill(release)
        step = report.step("archive_only_quarantined")
        self.assertEqual(step.status, "PASS", step.detail)
        restored_area = (Path(report.destination) / ARCHIVE_ONLY_AREA).resolve()
        self.assertTrue(restored_area.is_dir())
        self.assertNotIn(str(restored_area), [str(Path(p).resolve()) for p in sys.path if p])
        for path in restored_area.rglob("*"):
            self.assertNotIn(path.suffix, {".whl", ".pth", ".egg-link"})
            self.assertNotEqual(path.name, "entry_points.txt")

    def test_installer_actionable_artefacts_in_the_quarantine_area_are_refused(self) -> None:
        destinations = (f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/heretic-1.0-py3-none-any.whl",
                        f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/heretic.pth",
                        f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/heretic.egg-info/entry_points.txt",
                        f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/heretic.dist-info/METADATA")
        for i, dest in enumerate(destinations):
            with self.subTest(dest=dest), self.assertRaises(ReleaseRefused) as ctx:
                self.build(name=f"ao-{i}",
                           components=[Component("archive_only_source", self.notice, dest)])
            self.assertIn("archive-only", str(ctx.exception))

    def test_an_archive_only_source_cannot_be_placed_in_an_installable_area(self) -> None:
        with self.assertRaises(ReleaseRefused):
            self.build(name="ao-wheelhouse", components=[
                Component("archive_only_source", self.notice, f"{WHEELHOUSE}/README.md")])
        with self.assertRaises(ReleaseRefused):
            self.build(name="ao-elsewhere", components=[
                Component("archive_only_source", self.notice, "sources/readable/README.md")])

    def test_an_unknown_repo_id_cannot_claim_the_quarantine_area(self) -> None:
        with self.assertRaises(ReleaseRefused) as ctx:
            self.build(name="ao-unknown", components=[
                Component("archive_only_source", self.notice,
                          f"{ARCHIVE_ONLY_AREA}not__in__catalog/README.md")])
        self.assertIn("archive-only repo_id", str(ctx.exception))

    def test_another_kind_cannot_hide_inside_the_quarantine_area(self) -> None:
        with self.assertRaises(ReleaseRefused):
            self.build(name="ao-smuggle", components=[
                Component("doc", self.notice, f"{ARCHIVE_ONLY_AREA}{ARCHIVE_ONLY_REPO}/README.md")])

    def test_a_manifest_that_enables_archive_only_sources_fails_the_restore(self) -> None:
        release, manifest = self.build()
        manifest["archive_only"]["importable"] = True
        body = {k: v for k, v in manifest.items() if k not in ("manifest_digest", "signature")}
        manifest["manifest_digest"] = digest_of(body)
        (release / MANIFEST_NAME).write_text(
            json.dumps(sign_document(manifest, self.key), indent=2, sort_keys=True), encoding="utf-8")
        with self.assertRaises(RestoreRefused) as ctx:
            self.drill(release, name="ao-enabled")
        self.assertEqual([s.name for s in ctx.exception.report.failed], ["archive_only_quarantined"])


class S14_T06_LicenceAndSecurityChecklist(ReleaseFixture):
    """[S14-T06] The licence checklist must record a decision for every catalog entry; with every
    decision pending (D-05) it is incomplete, the security checklist is incomplete while manifest
    integrity is the HMAC placeholder (D-22), the release is therefore marked unreleasable, a
    release that requires releasability is refused, and no redistribution right is claimed."""

    def test_every_catalog_entry_is_recorded(self) -> None:
        checklist = license_checklist(self.catalog)
        self.assertEqual(checklist["total"], 42)
        self.assertEqual(len(checklist["items"]), 42)
        self.assertEqual({i["repo_id"] for i in checklist["items"]},
                         {e.repo_id for e in self.catalog})

    def test_all_pending_decisions_make_the_checklist_incomplete(self) -> None:
        checklist = license_checklist(self.catalog)
        self.assertFalse(checklist["complete"])
        self.assertEqual(len(checklist["pending"]), 42)
        self.assertEqual(checklist["approved"], 0)
        self.assertEqual(checklist["redistributable"], [])

    def test_a_missing_decision_is_reported_separately_from_pending(self) -> None:
        checklist = license_checklist(self.catalog, {self.catalog[0].repo_id: ""})
        self.assertEqual(checklist["missing"], [self.catalog[0].repo_id])
        self.assertEqual(len(checklist["pending"]), 41)
        self.assertFalse(checklist["complete"])

    def test_the_checklist_is_complete_only_when_every_entry_is_approved(self) -> None:
        approved = {e.repo_id: "approved_redistribution" for e in self.catalog}
        self.assertTrue(license_checklist(self.catalog, approved)["complete"])
        approved[self.catalog[3].repo_id] = "blocked"
        later = license_checklist(self.catalog, approved)
        self.assertFalse(later["complete"])
        self.assertEqual(later["blocked"], [self.catalog[3].repo_id])

    def test_the_release_is_marked_unreleasable_with_its_blockers(self) -> None:
        _release, manifest = self.build()
        self.assertEqual(manifest["release_status"], "unreleasable")
        blockers = " ".join(manifest["release_blockers"])
        self.assertIn("license_checklist_incomplete", blockers)
        self.assertIn("D-05", blockers)
        self.assertIn("security_checklist_incomplete", blockers)
        self.assertFalse(manifest["distribution"]["redistribution_claimed"])

    def test_a_release_that_requires_releasability_is_refused(self) -> None:
        with self.assertRaises(ReleaseRefused) as ctx:
            self.build(name="strict", require_releasable=True)
        self.assertIn("license_checklist_incomplete", str(ctx.exception))
        self.assertFalse((self.tmp / "releases" / "strict").exists())

    def test_the_security_checklist_cannot_be_completed_by_automation(self) -> None:
        every_pass = {name: "pass" for name in REQUIRED_SECURITY_CHECKS}
        self.assertTrue(security_checklist(every_pass)["complete"])
        realistic = dict(every_pass, asymmetric_signature="pending",
                         license_decisions_recorded="pending")
        checklist = security_checklist(realistic)
        self.assertFalse(checklist["complete"])
        self.assertEqual(checklist["outstanding"],
                         ["asymmetric_signature", "license_decisions_recorded"])

    def test_missing_security_items_count_as_not_run(self) -> None:
        checklist = security_checklist({"no_secrets_in_package": "pass"})
        self.assertEqual(checklist["items"]["offline_restore_verified"], "not_run")
        self.assertFalse(checklist["complete"])
        with self.assertRaises(ReleaseRefused):
            security_checklist({"made_up_item": "pass"})
        with self.assertRaises(ReleaseRefused):
            security_checklist({"no_secrets_in_package": "probably"})

    def test_even_a_fully_approved_release_still_needs_restore_evidence(self) -> None:
        """Licence and security complete is not enough: a profile still needs a drill."""
        with self.assertRaises(ReleaseRefused) as ctx:
            self.build(name="approved-no-profile", require_releasable=True,
                       license_decisions={e.repo_id: "approved_redistribution" for e in self.catalog},
                       security_checks={name: "pass" for name in REQUIRED_SECURITY_CHECKS})
        self.assertIn("no_supported_profile_declared", str(ctx.exception))

    def test_the_restore_reports_the_release_as_unreleasable(self) -> None:
        release, _ = self.build()
        report = self.drill(release)
        self.assertEqual(report.release_status, "unreleasable")
        self.assertTrue(report.release_blockers)
        self.assertEqual(report.status, "BLOCKED",
                         "a package that cannot be licensed must not report a clean PASS")


class S14_T07_Traceability(unittest.TestCase):
    """[S14-T07] Every S14 test ID is declared, mapped to a requirement and implemented."""

    def test_s14_ids_declared_mapped_implemented(self) -> None:
        declared_doc = json.loads(
            (ROOT / "docs/stages/S14/test_ids.json").read_text(encoding="utf-8"))
        declared = set(declared_doc["s14_tests"])
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S14-T\d{2})\]", source))
        self.assertEqual(declared, implemented)

        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        known_requirements = {r["id"] for r in tr["requirements"]}
        for req, ids in declared_doc["requirement_mappings"].items():
            self.assertIn(req, known_requirements, f"{req} is not a known requirement id")
            self.assertTrue(set(ids) <= declared, f"{req} maps to undeclared ids")

        # Fails until the stage lead merges docs/stages/S14/test_ids.json into traceability.json.
        self.assertTrue("s14_tests" in tr,
                        "the stage lead has not merged docs/stages/S14/test_ids.json into "
                        "configs/requirements/traceability.json yet")
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S14-")}
        self.assertEqual(mapped, declared)
        self.assertEqual(set(tr["s14_tests"]), declared)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
