"""S01 tests: disaster-proof preservation and restore, against local Git fixtures only.

Test IDs are mapped in configs/requirements/traceability.json ("s01_tests").
Every repository here is a throw-away fixture built by tests/recovery/s01_fixtures.py with the git CLI
under an isolated config. No network is used and **no vendored code is executed**: the fixtures plant a
post-checkout hook that would leave a marker file, and the tests assert the marker never appears.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT
from tests.recovery.s01_fixtures import LFS_OID, SCHEMA, entry, git, make_upstream, service

from llm_optimizer.domain.artifacts import Track
from llm_optimizer.domain.catalog import load_catalog
from llm_optimizer.domain.errors import NetworkDisabledError
from llm_optimizer.infrastructure.preservation import GitSubprocessAdapter
from llm_optimizer.infrastructure.preservation.restore import restore_bundle, restore_from_manifest
from llm_optimizer.infrastructure.schema_validation import validate
from llm_optimizer.ports.repository import IntegrityError, OverwriteRefused, PreservationStatus


def git_available() -> bool:
    return shutil.which("git") is not None


@unittest.skipUnless(git_available(), "git CLI not installed")
class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s01-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.root = self.tmp / "store"
        self.root.mkdir()
        # A private HOME, so a hook that writes to $HOME is detectable and harmless.
        self.home = self.tmp / "home"
        self.home.mkdir()
        self._old_home = os.environ.get("HOME")
        os.environ["HOME"] = str(self.home)
        self.addCleanup(lambda: os.environ.__setitem__("HOME", self._old_home or ""))
        self.svc = service(self.root)

    def assert_no_vendored_code_ran(self) -> None:
        self.assertFalse((self.home / "S01_HOOK_RAN").exists(),
                         "a hook from a preserved repository was executed")

    def upstream(self, name: str = "upstream", **kw) -> Path:
        return make_upstream(self.tmp, name, **kw)


class S01_T01_PreservationArtifacts(unittest.TestCase):
    """[S01-T01] The catalog is complete and every preservation manifest validates."""

    def test_catalog_has_42_unique_repositories(self) -> None:
        entries = load_catalog(ROOT / "manifests" / "repositories" / "catalog.json")
        self.assertEqual(len(entries), 42)
        self.assertEqual(len({e.repo_id for e in entries}), 42, "repo_ids must be unique")
        self.assertEqual(len({e.source_url for e in entries}), 42, "source urls must be unique")

    def test_archive_only_entries_are_never_executable(self) -> None:
        entries = load_catalog(ROOT / "manifests" / "repositories" / "catalog.json")
        archive_only = [e for e in entries if e.track is Track.ARCHIVE_ONLY]
        self.assertTrue(archive_only, "the catalog must mark the research tools archive-only")
        for e in archive_only:
            with self.subTest(repo=e.repo_id):
                self.assertFalse(e.executable, f"{e.repo_id} is archive-only and must not be executable")
                self.assertEqual(e.license_decision, "pending")


@unittest.skipUnless(git_available(), "git CLI not installed")
class S01_T02_SourceRevisionPins(_Fixture):
    """[S01-T02] Preservation pins the commit, refs, bundle hash and tree, and never overwrites."""

    def test_manifest_pins_the_revision_and_validates(self) -> None:
        up = self.upstream()
        manifest = self.svc.acquire(entry("fixture__repo", str(up)))
        self.assertEqual(manifest["status"], PreservationStatus.READY.value, manifest["reasons"])
        self.assertEqual(validate(manifest, SCHEMA), [], "the manifest must validate against its schema")

        expected_commit = git(up, "rev-parse", "HEAD")
        self.assertEqual(manifest["commit"], expected_commit, "the pinned commit is the real upstream HEAD")
        self.assertRegex(manifest["commit"], r"^[0-9a-f]{40}$")
        self.assertRegex(manifest["bundle_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(manifest["refs_digest"], r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(manifest["default_branch"], "main")
        self.assertGreaterEqual(manifest["refs_count"], 4, "branches and tags are all recorded")
        self.assert_no_vendored_code_ran()

    def test_every_artifact_named_in_the_manifest_exists_and_hashes(self) -> None:
        up = self.upstream()
        m = self.svc.acquire(entry("fixture__repo", str(up)))
        bundle = self.root / m["bundle"]["path"]
        self.assertTrue(bundle.is_file())
        self.assertTrue((self.root / m["mirror"]["path"]).is_dir())
        self.assertTrue((self.root / m["working_copy"]["path"]).is_dir())
        self.assertTrue((self.root / m["refs_snapshot_path"]).is_file())
        self.assertTrue((self.root / m["snapshot_manifest_path"]).is_file())

        recorded = (self.root / m["bundle"]["sha256_path"]).read_text().split()[0]
        self.assertEqual(recorded, m["bundle_sha256"], "the sidecar hash matches the manifest")
        self.svc.verify_existing(m)  # must not raise
        self.assertEqual(m["working_copy"]["head"], m["commit"])
        self.assertEqual(m["mirror"]["fsck"], "passed")

    def test_license_files_are_hashed(self) -> None:
        m = self.svc.acquire(entry("fixture__repo", str(self.upstream())))
        paths = {f["path"] for f in m["license_file_hashes"]}
        self.assertIn("LICENSE", paths)
        self.assertIn("NOTICE", paths)
        for f in m["license_file_hashes"]:
            self.assertRegex(f["sha256"], r"^[0-9a-f]{64}$")

    def test_resume_reverifies_and_does_not_refetch(self) -> None:
        up = self.upstream()
        first = self.svc.acquire(entry("fixture__repo", str(up)))
        # Move the upstream on; a resume must not pick up the new commit.
        (up / "later.txt").write_text("after preservation\n")
        git(up, "add", ".")
        git(up, "commit", "-q", "-m", "later work")
        second = self.svc.acquire(entry("fixture__repo", str(up)))
        self.assertEqual(second["commit"], first["commit"], "a completed manifest is immutable")
        self.assertEqual(second["bundle_sha256"], first["bundle_sha256"])

    def test_a_different_origin_for_the_same_id_is_refused(self) -> None:
        up1, up2 = self.upstream("up1"), self.upstream("up2")
        self.svc.acquire(entry("fixture__repo", str(up1)))
        os.remove(self.root / "manifests" / "repositories" / "fixture__repo.json")
        m = self.svc.acquire(entry("fixture__repo", str(up2)))
        self.assertEqual(m["status"], PreservationStatus.BLOCKED.value)
        self.assertEqual([r["code"] for r in m["reasons"]], ["OVERWRITE_REFUSED"])

    def test_corrupt_bundle_is_detected_on_reverification(self) -> None:
        up = self.upstream()
        m = self.svc.acquire(entry("fixture__repo", str(up)))
        bundle = self.root / m["bundle"]["path"]
        bundle.write_bytes(bundle.read_bytes() + b"corruption")
        with self.assertRaises(IntegrityError):
            self.svc.verify_existing(m)

    def test_disk_floor_blocks_without_attempting(self) -> None:
        up = self.upstream()
        tight = service(self.root, disk_floor_bytes=1 << 62)
        m = tight.acquire(entry("fixture__repo", str(up)))
        self.assertEqual(m["status"], PreservationStatus.BLOCKED.value)
        self.assertEqual([r["code"] for r in m["reasons"]], ["DISK_FLOOR"])
        self.assertIsNone(m["commit"], "nothing may be claimed when the attempt did not run")
        self.assertFalse((self.root / "archive" / "mirrors").exists())


@unittest.skipUnless(git_available(), "git CLI not installed")
class S01_T03_RestoreFromBundle(_Fixture):
    """[S01-T03] A repository is restorable from its bundle after the upstream is gone."""

    def test_restore_after_the_upstream_is_deleted(self) -> None:
        up = self.upstream()
        m = self.svc.acquire(entry("fixture__repo", str(up)))
        original_commit = m["commit"]
        shutil.rmtree(up)  # the disaster
        self.assertFalse(up.exists())

        dest = self.tmp / "restored"
        result = restore_from_manifest(GitSubprocessAdapter(offline=True), self.root, "fixture__repo", dest)
        self.assertEqual(result["commit"], original_commit, "the restore reproduces the pinned commit")
        self.assertEqual(result["bundle_sha256"], m["bundle_sha256"])
        self.assertTrue(result["refs_digest_checked"])
        self.assertEqual(result["snapshot_sha256"], m["snapshot_manifest_sha256"],
                         "the restored tree hashes to the recorded snapshot")
        self.assertTrue((dest / "README.md").is_file())
        self.assertTrue((dest / "pkg" / "mod.py").is_file())
        self.assert_no_vendored_code_ran()

    def test_restore_refuses_a_corrupt_bundle(self) -> None:
        self.svc.acquire(entry("fixture__repo", str(self.upstream())))
        manifest = json.loads((self.root / "manifests/repositories/fixture__repo.json").read_text())
        bundle = self.root / manifest["bundle"]["path"]
        bundle.write_bytes(b"not a bundle at all")
        with self.assertRaises(IntegrityError):
            restore_from_manifest(GitSubprocessAdapter(offline=True), self.root, "fixture__repo",
                                  self.tmp / "restored")
        self.assertFalse((self.tmp / "restored").exists(), "a failed restore leaves no partial destination")

    def test_restore_without_an_expected_hash_is_refused(self) -> None:
        self.svc.acquire(entry("fixture__repo", str(self.upstream())))
        manifest = json.loads((self.root / "manifests/repositories/fixture__repo.json").read_text())
        with self.assertRaises(IntegrityError) as cm:
            restore_bundle(GitSubprocessAdapter(offline=True), self.root / manifest["bundle"]["path"],
                           self.tmp / "restored", manifest["commit"])
        self.assertIn("refusing unverified restore", str(cm.exception))

    def test_restore_never_overwrites_an_existing_destination(self) -> None:
        self.svc.acquire(entry("fixture__repo", str(self.upstream())))
        dest = self.tmp / "restored"
        dest.mkdir()
        with self.assertRaises(OverwriteRefused):
            restore_from_manifest(GitSubprocessAdapter(offline=True), self.root, "fixture__repo", dest)

    def test_a_blocked_manifest_has_nothing_to_restore(self) -> None:
        tight = service(self.root, disk_floor_bytes=1 << 62)
        tight.acquire(entry("fixture__repo", str(self.upstream())))
        with self.assertRaises(IntegrityError):
            restore_from_manifest(GitSubprocessAdapter(offline=True), self.root, "fixture__repo",
                                  self.tmp / "restored")


@unittest.skipUnless(git_available(), "git CLI not installed")
class S01_T04_IncompleteClosure(_Fixture):
    """[S01-T04] Missing LFS objects or submodules fail closed as INCOMPLETE_CLOSURE, never READY."""

    def test_lfs_pointers_are_recorded_as_incomplete(self) -> None:
        m = self.svc.acquire(entry("fixture__lfs", str(self.upstream("up-lfs", lfs=True))))
        self.assertEqual(m["status"], PreservationStatus.INCOMPLETE_CLOSURE.value)
        self.assertEqual(m["closure"]["lfs"], "incomplete")
        self.assertTrue(m["lfs_patterns_present"])
        self.assertEqual([o["path"] for o in m["lfs_objects"]], ["weights.bin"])
        self.assertEqual(m["lfs_objects"][0]["oid"], LFS_OID)
        self.assertFalse(m["lfs_objects"][0]["captured"], "an uncaptured object must say so")
        self.assertIn("LFS_OBJECTS_NOT_CAPTURED", [r["code"] for r in m["reasons"]])
        self.assertEqual(validate(m, SCHEMA), [])

    def test_submodules_are_recorded_as_incomplete(self) -> None:
        m = self.svc.acquire(entry("fixture__sub", str(self.upstream("up-sub", submodule=True))))
        self.assertEqual(m["status"], PreservationStatus.INCOMPLETE_CLOSURE.value)
        self.assertEqual(m["closure"]["submodules"], "incomplete")
        self.assertEqual([s["path"] for s in m["submodules"]], ["third_party/dep"])
        self.assertEqual(m["submodules"][0]["url"], "https://example.invalid/dep.git")
        self.assertFalse(m["submodules"][0]["mirrored"], "a submodule is never fetched during preservation")
        self.assertIn("SUBMODULES_NOT_MIRRORED", [r["code"] for r in m["reasons"]])

    def test_a_plain_repository_is_ready_with_closure_not_applicable(self) -> None:
        m = self.svc.acquire(entry("fixture__plain", str(self.upstream("up-plain"))))
        self.assertEqual(m["status"], PreservationStatus.READY.value)
        self.assertEqual(m["closure"]["lfs"], "not_applicable")
        self.assertEqual(m["closure"]["submodules"], "not_applicable")

    def test_incomplete_closure_is_still_restorable_as_source(self) -> None:
        """Source preservation succeeds even when the closure is incomplete; the gap stays recorded."""
        self.svc.acquire(entry("fixture__lfs", str(self.upstream("up-lfs", lfs=True))))
        result = restore_from_manifest(GitSubprocessAdapter(offline=True), self.root, "fixture__lfs",
                                      self.tmp / "restored")
        self.assertEqual(result["closure"]["lfs"], "incomplete",
                         "the restore result must carry the closure gap forward")


@unittest.skipUnless(git_available(), "git CLI not installed")
class S01_T05_OfflineAndReport(_Fixture):
    """[S01-T05] Network is denied by default, nothing is executed, and the report is per repository."""

    def test_remote_urls_are_refused_offline(self) -> None:
        for url in ("https://github.com/example/repo.git", "git://example.invalid/repo.git",
                    "ssh://git@example.invalid/repo.git"):
            with self.subTest(url=url):
                m = self.svc.acquire(entry("fixture__remote", url))
                self.assertEqual(m["status"], PreservationStatus.BLOCKED.value)
                self.assertEqual([r["code"] for r in m["reasons"]], ["NETWORK_DISABLED"])
                self.assertIsNone(m["commit"], "a blocked acquisition must not claim a commit")
                os.remove(self.root / "manifests" / "repositories" / "fixture__remote.json")

    def test_the_adapter_itself_refuses_remote_urls_offline(self) -> None:
        with self.assertRaises(NetworkDisabledError):
            GitSubprocessAdapter(offline=True).remote_info("https://github.com/example/repo.git")

    def test_online_mode_still_refuses_non_https(self) -> None:
        """Online acquisition is opt-in and still restricted; this never contacts the network."""
        from llm_optimizer.ports.repository import RepositoryError
        with self.assertRaises(RepositoryError):
            GitSubprocessAdapter(offline=False).remote_info("git://example.invalid/repo.git")

    def test_report_lists_every_catalog_entry_with_its_status(self) -> None:
        entries = [entry("fixture__ok", str(self.upstream("up-ok"))),
                   entry("fixture__lfs", str(self.upstream("up-lfs", lfs=True))),
                   entry("fixture__blocked", "https://example.invalid/nope.git")]
        results = self.svc.acquire_all(entries)
        report = self.svc.build_report(entries, results, run={"mode": "offline-fixture", "approved_by": None})
        path = self.svc.write_report(report)
        self.assertTrue(path.is_file())

        self.assertEqual(report["catalog_size"], 3)
        statuses = {r["repo_id"]: r["status"] for r in report["repositories"]}
        self.assertEqual(statuses, {"fixture__ok": "READY",
                                    "fixture__lfs": "INCOMPLETE_CLOSURE",
                                    "fixture__blocked": "BLOCKED"})
        self.assertEqual(report["counts"], {"READY": 1, "INCOMPLETE_CLOSURE": 1, "BLOCKED": 1})
        blocked = next(r for r in report["repositories"] if r["repo_id"] == "fixture__blocked")
        self.assertIsNone(blocked["commit"], "no clone evidence may be fabricated for a blocked repo")
        self.assertTrue(blocked["reasons"], "a blocked repository must say why")
        ok = next(r for r in report["repositories"] if r["repo_id"] == "fixture__ok")
        self.assertGreater(ok["bundle_size_bytes"], 0, "sizes are measured, not estimated")
        self.assert_no_vendored_code_ran()

    def test_not_run_entries_are_reported_as_such(self) -> None:
        entries = [entry("fixture__never", "https://example.invalid/never.git")]
        report = self.svc.build_report(entries, [], run={"mode": "dry-run"})
        self.assertEqual(report["repositories"][0]["status"], "NOT_RUN")

    def test_preserved_working_copy_contains_no_executable_entry_point(self) -> None:
        """Preservation copies source; it never installs, builds or imports it."""
        m = self.svc.acquire(entry("fixture__repo", str(self.upstream())))
        vendor = self.root / m["working_copy"]["path"]
        self.assertTrue((vendor / "pkg" / "mod.py").is_file())
        self.assertFalse((vendor / "pkg" / "__pycache__").exists(), "nothing was imported")
        self.assertFalse(list(vendor.glob("*.egg-info")), "nothing was installed")
        self.assert_no_vendored_code_ran()


class S01_T06_Traceability(unittest.TestCase):
    """[S01-T06] every S01 test ID is declared, mapped to a requirement and implemented."""

    def test_s01_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s01_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S01-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S01-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
