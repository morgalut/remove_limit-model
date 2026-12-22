"""S03 recovery tests: real crash windows between the filesystem CAS and SQLite.

Test IDs are mapped in configs/requirements/traceability.json ("s03_tests").
A child process is killed with ``os._exit`` at a chosen point, so the state under test is a
genuine interrupted write rather than a simulated one. Offline: no network, no vendored code.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT, SRC

from llm_optimizer.domain.model_artifact import ModelArtifact, artifact_id_for
from llm_optimizer.domain.registry import DEFAULT_POINTER, NotFoundError
from llm_optimizer.infrastructure.persistence.cas import ContentAddressedStore
from llm_optimizer.infrastructure.persistence.migrations import integrity_check
from llm_optimizer.infrastructure.persistence.reconcile import startup_reconcile
from llm_optimizer.infrastructure.persistence.sqlite import SqliteRegistry
from llm_optimizer.application.register_artifact import RegisterArtifact

MIGRATIONS = ROOT / "migrations"
HELPER = Path(__file__).resolve().parent / "s03_crash_helper.py"


class S03_T05_CrashRecovery(unittest.TestCase):
    """[S03-T05] A crash never leaves a pointer to an incomplete artifact; orphans are reconciled."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s03r-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.store_root = self.tmp / "store"
        self.db = self.tmp / "registry.sqlite3"
        self.source = self.tmp / "src"
        self.source.mkdir()
        (self.source / "config.json").write_bytes(b'{"arch":"test"}')
        (self.source / "w.safetensors").write_bytes(b"\x07" * 4096)

    def crash_at(self, point: str) -> subprocess.CompletedProcess:
        proc = subprocess.run(
            [sys.executable, "-I", str(HELPER), str(SRC), str(self.store_root), str(self.db),
             str(self.source), point],
            capture_output=True, text=True, timeout=120, cwd=str(self.tmp))
        if point != "none":
            self.assertEqual(proc.returncode, -9 if proc.returncode < 0 else 9,
                             f"child should have died at {point!r}: {proc.stderr}")
        return proc

    def open_store(self) -> ContentAddressedStore:
        return ContentAddressedStore(self.store_root)

    def open_registry(self) -> SqliteRegistry:
        reg = SqliteRegistry(self.db, migrations_dir=MIGRATIONS)
        self.addCleanup(reg.close)
        return reg

    # ---------------------------------------------------------------- staged
    def test_crash_before_publish_leaves_only_an_orphan_staging_dir(self) -> None:
        self.crash_at("staged")
        store = self.open_store()
        registry = self.open_registry()
        orphans = [p.name for p in store.tmp_dir.iterdir()]
        self.assertEqual(len(orphans), 1, "the interrupted staging directory must still be on disk")
        self.assertEqual(store.list_digests(), [], "nothing may be published")
        self.assertEqual(registry.artifact_digests(), set(), "nothing may be registered")

        report = startup_reconcile(store, registry)
        self.assertEqual(report.removed_tmp, orphans, "reconciliation removes the orphan staging directory")
        self.assertEqual(report.unregistered_cas, [])
        self.assertEqual(report.missing_cas, [])
        self.assertEqual(list(store.tmp_dir.iterdir()), [])
        self.assertEqual(registry.verify_audit_chain(), [])

    def test_retry_after_a_staging_crash_succeeds(self) -> None:
        self.crash_at("staged")
        store = self.open_store()
        registry = self.open_registry()
        startup_reconcile(store, registry)
        result = RegisterArtifact(store, registry, actor="retry").execute(self.source, "model")
        self.assertTrue(result.created)
        self.assertEqual(store.verify(result.stored.digest).digest, result.stored.digest)

    def test_cleanup_respects_a_grace_period(self) -> None:
        """A staging directory of a *live* importer must not be removed by a concurrent reconcile."""
        self.crash_at("staged")
        store = self.open_store()
        before = [p.name for p in store.tmp_dir.iterdir()]
        self.assertEqual(store.cleanup_tmp(older_than_seconds=3600), [],
                         "a recent staging directory may still belong to a running import")
        self.assertEqual([p.name for p in store.tmp_dir.iterdir()], before)
        self.assertEqual(store.cleanup_tmp(older_than_seconds=0.0), before)

    # ------------------------------------------------------------- published
    def test_crash_after_publish_leaves_a_verifiable_unregistered_object(self) -> None:
        self.crash_at("published")
        store = self.open_store()
        registry = self.open_registry()
        digests = store.list_digests()
        self.assertEqual(len(digests), 1, "the published object survives the crash")
        digest = digests[0]
        self.assertEqual(store.verify(digest).digest, digest, "a published object is complete and verifiable")
        self.assertEqual(registry.artifact_digests(), set(), "the registry row was never written")

        report = startup_reconcile(store, registry)
        self.assertEqual(report.unregistered_cas, [digest], "the orphan object is reported, not hidden")
        self.assertEqual(report.missing_cas, [])
        self.assertTrue(store.exists(digest), "reconciliation must never delete CAS content")

    def test_pointer_cannot_reference_an_unregistered_object(self) -> None:
        self.crash_at("published")
        store = self.open_store()
        registry = self.open_registry()
        digest = store.list_digests()[0]
        with self.assertRaises(NotFoundError):
            registry.initialize_pointer(DEFAULT_POINTER, artifact_id_for(digest), actor="tester")
        self.assertIsNone(registry.active_pointer(DEFAULT_POINTER),
                          "no pointer may reference an artifact the registry does not know")

    def test_retry_adopts_the_published_object_idempotently(self) -> None:
        self.crash_at("published")
        store = self.open_store()
        registry = self.open_registry()
        digest = store.list_digests()[0]
        startup_reconcile(store, registry)

        result = RegisterArtifact(store, registry, actor="retry").execute(self.source, "model")
        self.assertEqual(result.stored.digest, digest)
        self.assertFalse(result.stored.created, "the existing CAS object is adopted, not rewritten")
        self.assertTrue(result.created, "the registry row is created on the retry")
        self.assertEqual(store.list_digests(), [digest], "no duplicate object is published")

        after = startup_reconcile(store, registry)
        self.assertEqual(after.unregistered_cas, [], "the orphan is resolved")
        promotion = registry.initialize_pointer(DEFAULT_POINTER, result.artifact.id, actor="tester")
        self.assertEqual(promotion.new_generation, 1)
        self.assertEqual(registry.verify_audit_chain(), [])

    def test_quarantined_object_is_reported_as_missing(self) -> None:
        store = self.open_store()
        registry = self.open_registry()
        result = RegisterArtifact(store, registry, actor="tester").execute(self.source, "model")
        store.quarantine(result.stored.digest)
        report = startup_reconcile(store, registry)
        self.assertEqual(report.missing_cas, [result.stored.digest],
                         "a registered artifact whose bytes are gone must be reported")
        self.assertEqual(report.unregistered_cas, [])

    # ------------------------------------------------------------ mid-commit
    def test_crash_inside_a_transaction_rolls_back(self) -> None:
        self.crash_at("mid_commit")
        self.assertEqual(integrity_check(self.db), "ok", "WAL recovery must leave a consistent database")
        registry = self.open_registry()
        self.assertEqual(registry.artifact_digests(), set(), "an uncommitted insert must not survive")
        rows = registry.conn.execute("SELECT count(*) FROM artifacts").fetchone()[0]
        self.assertEqual(rows, 0)
        self.assertEqual(registry.audit_events(), [])
        self.assertEqual(registry.verify_audit_chain(), [])
        # The database is still usable after recovery.
        result = RegisterArtifact(self.open_store(), registry, actor="after-crash").execute(self.source, "model")
        self.assertTrue(result.created)

    def test_reconcile_reports_pending_outbox(self) -> None:
        store = self.open_store()
        registry = self.open_registry()
        RegisterArtifact(store, registry, actor="tester").execute(self.source, "model")
        report = startup_reconcile(store, registry)
        self.assertGreaterEqual(report.pending_outbox, 1,
                                "undelivered audit records must be visible to the operator")
        self.assertIn("reconcile.completed", [e.action for e in registry.audit_events()])

    def test_child_without_a_fault_completes_the_whole_flow(self) -> None:
        """Control case: the same helper, no crash - proving the crash states above are caused by the fault."""
        proc = self.crash_at("none")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        store = self.open_store()
        registry = self.open_registry()
        digest = proc.stdout.strip()
        self.assertEqual(store.list_digests(), [digest])
        self.assertEqual(registry.artifact_digests(), {digest})
        self.assertEqual(startup_reconcile(store, registry).unregistered_cas, [])
        self.assertEqual(list(store.tmp_dir.iterdir()), [], "a clean run leaves no staging directory")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
