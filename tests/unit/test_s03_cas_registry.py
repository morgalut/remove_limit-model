"""S03 unit tests: immutable CAS, canonical manifests, registry CAS-swap and audit chain.

Test IDs are mapped in configs/requirements/traceability.json ("s03_tests").
Every test builds its own temporary store + database; nothing here touches the repository.
"""

from __future__ import annotations

import json
import re
import os
import sqlite3
import stat
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.application.promote import PromoteCandidate
from llm_optimizer.application.register_artifact import RegisterArtifact
from llm_optimizer.application.restore import RestoreVersion
from llm_optimizer.domain.canonical import canonical_json, digest_of
from llm_optimizer.domain.errors import InvariantViolation
from llm_optimizer.domain.model_artifact import (
    ArtifactManifest,
    DatasetSnapshot,
    FileEntry,
    IntegrityError,
    ModelArtifact,
    UnsafeImportError,
    artifact_id_for,
    validate_relpath,
)
from llm_optimizer.domain.registry import (
    DEFAULT_POINTER,
    ActivePointer,
    Approval,
    ApprovalDecision,
    NotFoundError,
    PromotionRejected,
    StaleGenerationError,
)
from llm_optimizer.infrastructure.persistence.cas import ContentAddressedStore, ImportLimits
from llm_optimizer.infrastructure.persistence.events import JsonlAuditLog, drain_outbox, pending_outbox
from llm_optimizer.infrastructure.persistence.migrations import (
    MigrationError,
    backup_database,
    current_version,
    discover,
    integrity_check,
)
from llm_optimizer.infrastructure.persistence.sqlite import SqliteRegistry

MIGRATIONS = ROOT / "migrations"


def write_tree(base: Path, files: dict[str, bytes]) -> Path:
    """Create a source tree; returns its root."""
    for rel, data in files.items():
        p = base.joinpath(*rel.split("/"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return base


def approval(candidate_id: str, *, approval_id: str = "apr-1", decision: str = "approved",
             evidence: str = "evidence/S07/gates.json#sha256:abc") -> Approval:
    return Approval(approval_id=approval_id, candidate_id=candidate_id, approver="owner",
                    decision=ApprovalDecision(decision), gates_evidence_ref=evidence, policy_id="quality-safety-v1")


class _Case(unittest.TestCase):
    """Temporary CAS + registry for one test."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s03-")
        self.tmp = Path(self._tmp.name)
        self.store = ContentAddressedStore(self.tmp / "store")
        self.registry = SqliteRegistry(self.tmp / "db" / "registry.sqlite3", migrations_dir=MIGRATIONS)
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(self.registry.close)

    def source(self, files: dict[str, bytes], name: str = "src") -> Path:
        return write_tree(self.tmp / name, files)

    def register(self, files: dict[str, bytes], *, kind: str = "model", name: str = "src", **kw):
        svc = RegisterArtifact(self.store, self.registry, actor="tester")
        return svc.execute(self.source(files, name), kind, **kw)


class S03_T01_ImmutableImport(_Case):
    """[S03-T01] Import is content-addressed, canonical, idempotent and leaves the original untouched."""

    def test_digest_is_canonical_and_independent_of_import_order(self) -> None:
        files = {"config.json": b'{"a":1}', "weights/w.safetensors": b"\x00\x01\x02", "readme.md": b"hi"}
        a = self.store.import_path(self.source(files, "a"), "model")
        b = self.store.import_path(self.source(dict(reversed(list(files.items()))), "b"), "model")
        self.assertEqual(a.digest, b.digest, "digest must not depend on filesystem walk order")
        self.assertTrue(a.created)
        self.assertFalse(b.created, "second import of identical content is an idempotent duplicate")
        # The manifest on disk is canonical JSON of the manifest the caller got back.
        raw = (a.path / "manifest.json").read_bytes()
        self.assertEqual(raw, canonical_json(a.manifest.to_dict()).encode("utf-8"))
        self.assertEqual(a.manifest.digest, a.digest)
        self.assertEqual(digest_of(a.manifest.to_dict()), a.digest)

    def test_single_byte_change_changes_the_digest(self) -> None:
        a = self.store.import_path(self.source({"w.safetensors": b"\x00" * 16}, "a"), "model")
        b = self.store.import_path(self.source({"w.safetensors": b"\x00" * 15 + b"\x01"}, "b"), "model")
        self.assertNotEqual(a.digest, b.digest)

    def test_rename_changes_the_digest(self) -> None:
        a = self.store.import_path(self.source({"w.safetensors": b"x"}, "a"), "model")
        b = self.store.import_path(self.source({"renamed.safetensors": b"x"}, "b"), "model")
        self.assertNotEqual(a.digest, b.digest, "the manifest binds path as well as content")

    def test_kind_is_part_of_the_identity(self) -> None:
        a = self.store.import_path(self.source({"f.json": b"{}"}, "a"), "model")
        b = self.store.import_path(self.source({"f.json": b"{}"}, "b"), "dataset")
        self.assertNotEqual(a.digest, b.digest)

    def test_original_source_is_never_modified(self) -> None:
        files = {"config.json": b'{"a":1}', "weights/w.safetensors": b"\x00\x01"}
        src = self.source(files)
        before = {p: (p.read_bytes(), p.stat().st_mode) for p in sorted(src.rglob("*")) if p.is_file()}
        self.store.import_path(src, "model")
        after = {p: (p.read_bytes(), p.stat().st_mode) for p in sorted(src.rglob("*")) if p.is_file()}
        self.assertEqual(before, after, "import must not touch the original bytes or permissions")

    def test_published_object_is_read_only(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x"}), "model")
        obj = stored.path
        self.assertFalse(os.access(obj, os.W_OK), "object directory must not be writable")
        for f in (obj / "data").rglob("*"):
            if f.is_file():
                self.assertEqual(stat.S_IMODE(f.stat().st_mode), 0o444, f"{f} must be read-only")
        with self.assertRaises(PermissionError):
            (obj / "data" / "w.safetensors").write_bytes(b"tampered")

    def test_registration_records_lineage_and_is_idempotent(self) -> None:
        base = self.register({"w.safetensors": b"base"}, name="base")
        self.assertTrue(base.created)
        child = self.register({"w.safetensors": b"child"}, name="child",
                              parent_ids=[base.artifact.id], base_id=base.artifact.id)
        self.assertEqual(child.artifact.parent_ids, (base.artifact.id,))
        self.assertFalse(child.artifact.is_original)
        self.assertTrue(base.artifact.is_original)
        self.assertEqual(self.registry.lineage(child.artifact.id), [base.artifact.id])
        again = self.register({"w.safetensors": b"child"}, name="child2",
                              parent_ids=[base.artifact.id], base_id=base.artifact.id)
        self.assertFalse(again.created, "re-registering the same digest must not create a second row")
        self.assertEqual(again.artifact.id, child.artifact.id)
        self.assertEqual(len(self.registry.artifact_digests()), 2)

    def test_artifact_id_derives_from_the_digest(self) -> None:
        r = self.register({"w.safetensors": b"x"})
        self.assertEqual(r.artifact.id, artifact_id_for(r.stored.digest))

    def test_unknown_lineage_is_rejected_before_any_bytes_are_copied(self) -> None:
        with self.assertRaises(NotFoundError):
            self.register({"w.safetensors": b"x"}, parent_ids=["art-does-not-exist"])
        self.assertEqual(self.store.list_digests(), [], "no CAS object may be published for a rejected import")

    def test_manifest_rejects_duplicate_and_unsorted_entries(self) -> None:
        a = FileEntry(path="a.json", size=1, sha256="0" * 64)
        b = FileEntry(path="b.json", size=1, sha256="1" * 64)
        with self.assertRaises(InvariantViolation):
            ArtifactManifest(kind="model", files=(a, a))
        with self.assertRaises(InvariantViolation):
            ArtifactManifest(kind="model", files=(b, a))  # unsorted
        with self.assertRaises(InvariantViolation):
            ArtifactManifest(kind="model", files=())
        # A file may not also be a directory prefix of another entry.
        with self.assertRaises(InvariantViolation):
            ArtifactManifest.build("model", [FileEntry(path="w", size=1, sha256="0" * 64),
                                             FileEntry(path="w/inner", size=1, sha256="1" * 64)])

    def test_registry_rejects_metadata_that_contradicts_the_manifest(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x"}), "model")
        bad = ModelArtifact(id=artifact_id_for(stored.digest), digest=stored.digest, kind="model",
                            size_bytes=stored.manifest.total_size + 1, file_count=len(stored.manifest.files))
        with self.assertRaises(InvariantViolation):
            self.registry.register_artifact(bad, stored.manifest, actor="tester")

    def test_dataset_snapshot_refuses_split_leakage(self) -> None:
        with self.assertRaises(InvariantViolation):
            DatasetSnapshot(id="ds-1", content_hash="sha256:" + "a" * 64,
                            splits={"train": ("s1", "s2"), "holdout": ("s2",)}, source="local", license="cc-by-4.0")
        ok = DatasetSnapshot(id="ds-1", content_hash="sha256:" + "a" * 64,
                             splits={"train": ("s1",), "holdout": ("s2",)}, source="local", license="cc-by-4.0")
        self.assertEqual(ok.split_ids, ("holdout", "train"))


class S03_T02_IntegrityAndQuarantine(_Case):
    """[S03-T02] Corrupted content fails verification, is quarantined and can never be promoted."""

    def corrupt(self, stored, payload: bytes = b"tampered!!") -> None:
        target = stored.path / "data" / "w.safetensors"
        os.chmod(stored.path, 0o700)
        os.chmod(stored.path / "data", 0o700)
        os.chmod(target, 0o600)
        target.write_bytes(payload)

    def test_verify_accepts_an_untouched_object(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x" * 32}), "model")
        self.assertEqual(self.store.verify(stored.digest).digest, stored.digest)

    def test_content_mismatch_is_detected_and_quarantined(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x" * 32}), "model")
        self.corrupt(stored)
        with self.assertRaises(IntegrityError) as cm:
            self.store.verify(stored.digest)
        self.assertIn("content mismatch", str(cm.exception))
        self.assertIsNotNone(cm.exception.quarantined_to)
        self.assertFalse(self.store.exists(stored.digest), "a corrupt object must leave the CAS namespace")
        self.assertTrue(Path(cm.exception.quarantined_to).is_dir(), "quarantined bytes are preserved, not deleted")

    def test_truncated_file_is_detected(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x" * 32}), "model")
        self.corrupt(stored, b"")
        with self.assertRaises(IntegrityError):
            self.store.verify(stored.digest)

    def test_extra_file_is_detected(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x" * 32}), "model")
        os.chmod(stored.path, 0o700)
        os.chmod(stored.path / "data", 0o700)
        (stored.path / "data" / "extra.txt").write_bytes(b"smuggled")
        with self.assertRaises(IntegrityError) as cm:
            self.store.verify(stored.digest)
        self.assertIn("file set mismatch", str(cm.exception))

    def test_non_canonical_manifest_is_detected(self) -> None:
        stored = self.store.import_path(self.source({"w.safetensors": b"x"}), "model")
        os.chmod(stored.path, 0o700)
        m = stored.path / "manifest.json"
        os.chmod(m, 0o600)
        m.write_bytes(json.dumps(stored.manifest.to_dict(), indent=2).encode("utf-8"))
        with self.assertRaises(IntegrityError) as cm:
            self.store.verify(stored.digest)
        self.assertIn("canonical", str(cm.exception))

    def test_missing_object_fails_closed(self) -> None:
        with self.assertRaises(IntegrityError):
            self.store.verify("sha256:" + "b" * 64)

    def test_promotion_reverifies_and_records_the_failure(self) -> None:
        base = self.register({"w.safetensors": b"base"}, name="base")
        cand = self.register({"w.safetensors": b"cand"}, name="cand", parent_ids=[base.artifact.id])
        self.registry.initialize_pointer(DEFAULT_POINTER, base.artifact.id, actor="tester")
        self.registry.record_approval(approval(cand.artifact.id), actor="owner")
        self.corrupt(cand.stored, b"swapped weights")

        svc = PromoteCandidate(self.store, self.registry, actor="tester")
        with self.assertRaises(IntegrityError):
            svc.execute(cand.artifact.id, 1, "apr-1")
        pointer = self.registry.active_pointer(DEFAULT_POINTER)
        self.assertEqual(pointer.artifact_id, base.artifact.id, "a failed verification must not move the pointer")
        self.assertEqual(pointer.generation, 1)
        actions = [e.action for e in self.registry.audit_events()]
        self.assertIn("artifact.integrity_failed", actions, "the failure must be in the audit log")


class S03_T03_UnsafeImportRejected(_Case):
    """[S03-T03] Path escape, symlinks, special files and code-executing formats are refused."""

    def test_relpath_validation(self) -> None:
        for bad in ("/abs/path", "../escape", "a/../../b", "", ".", "a//b", "a/./b", "C:/x"):
            with self.subTest(bad=bad), self.assertRaises((InvariantViolation, UnsafeImportError)):
                validate_relpath(bad)
        self.assertEqual(validate_relpath("weights/model.safetensors"), "weights/model.safetensors")

    def test_symlink_escaping_the_root_is_rejected(self) -> None:
        outside = self.tmp / "secret.txt"
        outside.write_bytes(b"ssh-key")
        src = self.source({"config.json": b"{}"})
        os.symlink(outside, src / "link.txt")
        with self.assertRaises(UnsafeImportError) as cm:
            self.store.import_path(src, "model")
        self.assertIn("symlink_escapes_root", str(cm.exception))
        self.assertEqual(self.store.list_digests(), [])

    def test_directory_symlink_is_rejected(self) -> None:
        src = self.source({"config.json": b"{}", "inner/w.safetensors": b"x"})
        os.symlink(src / "inner", src / "alias")
        with self.assertRaises(UnsafeImportError) as cm:
            self.store.import_path(src, "model")
        self.assertIn("symlink_to_directory", str(cm.exception))

    def test_source_itself_may_not_be_a_symlink(self) -> None:
        real = self.source({"config.json": b"{}"})
        link = self.tmp / "link-src"
        os.symlink(real, link)
        with self.assertRaises(UnsafeImportError) as cm:
            self.store.import_path(link, "model")
        self.assertIn("source_is_symlink", str(cm.exception))

    def test_fifo_is_rejected(self) -> None:
        src = self.source({"config.json": b"{}"})
        os.mkfifo(src / "pipe")
        with self.assertRaises(UnsafeImportError) as cm:
            self.store.import_path(src, "model")
        self.assertIn("special_file", str(cm.exception))

    def test_pickle_formats_are_rejected_by_default(self) -> None:
        for name in ("model.pkl", "weights.pt", "ckpt.ckpt", "x.joblib"):
            with self.subTest(name=name):
                src = self.source({name: b"\x80\x04garbage"}, name=f"src-{name}")
                with self.assertRaises(UnsafeImportError) as cm:
                    self.store.import_path(src, "model")
                self.assertIn("pickle_not_allowed", str(cm.exception))

    def test_pickle_stream_hidden_in_a_bin_file_is_sniffed(self) -> None:
        src = self.source({"pytorch_model.bin": b"\x80\x04\x95payload"})
        with self.assertRaises(UnsafeImportError) as cm:
            self.store.import_path(src, "model")
        self.assertIn("pickle", str(cm.exception))

    def test_pickle_allowed_only_on_explicit_opt_in(self) -> None:
        permissive = ContentAddressedStore(self.tmp / "store2", allow_pickle=True)
        stored = permissive.import_path(self.source({"model.pkl": b"\x80\x04x"}), "model")
        self.assertTrue(stored.created)

    def test_empty_and_missing_sources_fail_closed(self) -> None:
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaises(UnsafeImportError):
            self.store.import_path(empty, "model")
        with self.assertRaises(UnsafeImportError):
            self.store.import_path(self.tmp / "nope", "model")

    def test_limits_are_enforced(self) -> None:
        small = ContentAddressedStore(self.tmp / "store3", limits=ImportLimits(max_files=1))
        with self.assertRaises(UnsafeImportError) as cm:
            small.import_path(self.source({"a.json": b"1", "b.json": b"2"}), "model")
        self.assertIn("too_many_files", str(cm.exception))
        tiny = ContentAddressedStore(self.tmp / "store4", limits=ImportLimits(max_file_bytes=4))
        with self.assertRaises(UnsafeImportError) as cm:
            tiny.import_path(self.source({"a.json": b"123456"}, name="big"), "model")
        self.assertIn("too_large", str(cm.exception))


class S03_T06_AuditAndBackup(_Case):
    """[S03-T06] Append-only hash-chained audit, at-least-once outbox delivery, backup integrity."""

    def test_audit_chain_links_every_change(self) -> None:
        r = self.register({"w.safetensors": b"x"})
        self.registry.initialize_pointer(DEFAULT_POINTER, r.artifact.id, actor="tester")
        events = self.registry.audit_events()
        self.assertEqual([e.action for e in events], ["artifact.registered", "pointer.initialized"])
        self.assertEqual(self.registry.verify_audit_chain(), [], "a fresh chain must verify")
        self.assertEqual(events[0].prev_hash, "sha256:" + "0" * 64)
        self.assertEqual(events[1].prev_hash, events[0].event_hash)

    def test_tampering_with_an_audit_row_is_detected(self) -> None:
        r = self.register({"w.safetensors": b"x"})
        self.registry.initialize_pointer(DEFAULT_POINTER, r.artifact.id, actor="tester")
        # Simulate an attacker with direct database access who also removes the append-only guard:
        # the hash chain is the second line of defence and must still expose the edit.
        self.registry.conn.execute("DROP TRIGGER audit_events_no_update")
        self.registry.conn.execute("UPDATE audit_events SET actor='mallory' WHERE event_id=1")
        problems = self.registry.verify_audit_chain()
        self.assertTrue(problems, "a rewritten payload must break the hash chain")
        self.assertIn("event_hash mismatch", problems[0])

    def test_audit_events_cannot_be_deleted_or_updated(self) -> None:
        self.register({"w.safetensors": b"x"})
        for sql in ("DELETE FROM audit_events WHERE event_id=1",
                    "UPDATE audit_events SET event_hash='sha256:" + "f" * 64 + "' WHERE event_id=1"):
            with self.subTest(sql=sql.split()[0]), self.assertRaises(sqlite3.IntegrityError):
                self.registry.conn.execute(sql)

    def test_outbox_drain_is_at_least_once_and_deduplicates(self) -> None:
        r = self.register({"w.safetensors": b"x"})
        self.registry.initialize_pointer(DEFAULT_POINTER, r.artifact.id, actor="tester")
        log = JsonlAuditLog(self.tmp / "audit.jsonl")
        pending = pending_outbox(self.registry.conn)
        self.assertEqual(len(pending), 2)
        self.assertEqual(drain_outbox(self.registry.conn, log), 2)
        self.assertEqual(pending_outbox(self.registry.conn), [], "drained rows are marked delivered")
        self.assertEqual(drain_outbox(self.registry.conn, log), 0, "a second drain delivers nothing new")
        self.assertEqual(len(log.read_all()), 2)

    def test_replayed_delivery_does_not_duplicate_lines(self) -> None:
        r = self.register({"w.safetensors": b"x"})
        log = JsonlAuditLog(self.tmp / "audit.jsonl")
        rows = pending_outbox(self.registry.conn)
        self.assertEqual(log.append(rows), 1)
        self.assertEqual(log.append(rows), 0, "crash between append and mark must not duplicate the record")
        self.assertEqual(len(log.read_all()), 1)
        self.assertEqual(log.last_outbox_id(), rows[0]["outbox_id"])
        self.assertIn(r.artifact.id, json.dumps(log.read_all()))

    def test_migrations_are_discovered_and_recorded(self) -> None:
        migs = discover(MIGRATIONS)
        self.assertTrue(migs, "migrations/ must ship at least the initial schema")
        self.assertEqual([m.version for m in migs], sorted(m.version for m in migs))
        self.assertEqual(current_version(self.registry.conn), max(m.version for m in migs))
        self.assertEqual(integrity_check(self.registry.db_path), "ok")

    def test_modified_applied_migration_is_refused(self) -> None:
        self.registry.conn.execute(
            "UPDATE schema_version SET checksum='sha256:" + "0" * 64 + "' WHERE version=1")
        with self.assertRaises(MigrationError) as cm:
            SqliteRegistry(self.registry.db_path, migrations_dir=MIGRATIONS).close()
        self.assertIn("checksum", str(cm.exception))

    def test_backup_is_consistent_and_verifiable(self) -> None:
        r = self.register({"w.safetensors": b"x"})
        self.registry.initialize_pointer(DEFAULT_POINTER, r.artifact.id, actor="tester")
        dest = backup_database(self.registry.conn, self.tmp / "backup" / "registry.sqlite3")
        self.assertEqual(integrity_check(dest), "ok")
        copy = SqliteRegistry(dest, migrations_dir=MIGRATIONS, run_migrations=False)
        self.addCleanup(copy.close)
        self.assertEqual(copy.active_pointer(DEFAULT_POINTER).artifact_id, r.artifact.id)
        self.assertEqual(copy.verify_audit_chain(), [], "the backup carries an intact audit chain")


class S03_T04_PointerRules(_Case):
    """[S03-T04] Compare-and-swap promotion rules (single-process cases; see tests/concurrency)."""

    def setUp(self) -> None:
        super().setUp()
        self.base = self.register({"w.safetensors": b"base"}, name="base")
        self.cand = self.register({"w.safetensors": b"cand"}, name="cand", parent_ids=[self.base.artifact.id])
        self.registry.initialize_pointer(DEFAULT_POINTER, self.base.artifact.id, actor="tester")

    def test_pointer_cannot_reference_an_unregistered_artifact(self) -> None:
        with self.assertRaises(NotFoundError):
            self.registry.initialize_pointer("other", "art-" + "0" * 32, actor="tester")
        with self.assertRaises(NotFoundError):
            self.registry.promote(DEFAULT_POINTER, "art-" + "0" * 32, 1, "apr-1", actor="tester")

    def test_promotion_requires_an_approved_approval(self) -> None:
        with self.assertRaises(PromotionRejected):
            self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 1, "apr-missing", actor="tester")
        self.registry.record_approval(approval(self.cand.artifact.id, approval_id="apr-rej", decision="rejected"),
                                      actor="owner")
        with self.assertRaises(PromotionRejected):
            self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 1, "apr-rej", actor="tester")
        self.assertEqual(self.registry.active_pointer(DEFAULT_POINTER).artifact_id, self.base.artifact.id)

    def test_approval_for_a_different_candidate_is_refused(self) -> None:
        self.registry.record_approval(approval(self.base.artifact.id, approval_id="apr-base"), actor="owner")
        with self.assertRaises(PromotionRejected):
            self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 1, "apr-base", actor="tester")

    def test_approval_cannot_be_used_twice(self) -> None:
        third = self.register({"w.safetensors": b"third"}, name="third")
        self.registry.record_approval(approval(self.cand.artifact.id, approval_id="apr-1"), actor="owner")
        self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 1, "apr-1", actor="tester")
        self.registry.record_approval(approval(third.artifact.id, approval_id="apr-1b"), actor="owner")
        self.registry.restore(DEFAULT_POINTER, self.base.artifact.id, 2, actor="tester", reason="rollback")
        with self.assertRaises(PromotionRejected):
            self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 3, "apr-1", actor="tester")

    def test_stale_generation_is_rejected(self) -> None:
        self.registry.record_approval(approval(self.cand.artifact.id), actor="owner")
        with self.assertRaises(StaleGenerationError):
            self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 0, "apr-1", actor="tester")
        with self.assertRaises(StaleGenerationError):
            self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 7, "apr-1", actor="tester")
        self.assertEqual(self.registry.active_pointer(DEFAULT_POINTER).generation, 1)

    def test_an_approval_requires_gate_evidence(self) -> None:
        with self.assertRaises(InvariantViolation):
            Approval(approval_id="apr-x", candidate_id=self.cand.artifact.id, approver="owner",
                     decision=ApprovalDecision.APPROVED, gates_evidence_ref="", policy_id="quality-safety-v1")

    def test_promoting_the_active_artifact_is_refused(self) -> None:
        self.registry.record_approval(approval(self.base.artifact.id, approval_id="apr-same"), actor="owner")
        with self.assertRaises(PromotionRejected):
            self.registry.promote(DEFAULT_POINTER, self.base.artifact.id, 1, "apr-same", actor="tester")

    def test_restore_returns_to_the_previous_baseline(self) -> None:
        self.registry.record_approval(approval(self.cand.artifact.id), actor="owner")
        self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 1, "apr-1", actor="tester")
        self.assertEqual(self.registry.active_pointer(DEFAULT_POINTER).artifact_id, self.cand.artifact.id)
        svc = RestoreVersion(self.store, self.registry, actor="tester")
        p = svc.restore_previous(reason="regression in tool use")
        self.assertEqual(p.artifact_id, self.base.artifact.id)
        ptr = self.registry.active_pointer(DEFAULT_POINTER)
        self.assertEqual(ptr.artifact_id, self.base.artifact.id)
        self.assertEqual(ptr.generation, 3, "rollback moves forward in generations; history is append-only")
        self.assertEqual([h.new_generation for h in self.registry.pointer_history(DEFAULT_POINTER)], [1, 2, 3])
        self.assertEqual(self.registry.verify_audit_chain(), [])

    def test_restore_refuses_an_artifact_that_was_never_active(self) -> None:
        other = self.register({"w.safetensors": b"other"}, name="other")
        with self.assertRaises(PromotionRejected):
            self.registry.restore(DEFAULT_POINTER, other.artifact.id, 1, actor="tester", reason="guess")

    def test_restore_requires_a_reason(self) -> None:
        self.registry.record_approval(approval(self.cand.artifact.id), actor="owner")
        self.registry.promote(DEFAULT_POINTER, self.cand.artifact.id, 1, "apr-1", actor="tester")
        with self.assertRaises(InvariantViolation):
            self.registry.restore(DEFAULT_POINTER, self.base.artifact.id, 2, actor="tester", reason="")

    def test_promotion_invariants_are_enforced_by_the_value_object(self) -> None:
        with self.assertRaises(InvariantViolation):
            ActivePointer(name=DEFAULT_POINTER, artifact_id="art-x", generation=0)

    def test_baseline_artifact_row_is_immutable(self) -> None:
        with self.assertRaises(sqlite3.IntegrityError):
            self.registry.conn.execute("UPDATE artifacts SET digest='sha256:" + "0" * 64 + "' WHERE artifact_id=?",
                                       (self.base.artifact.id,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.registry.conn.execute("DELETE FROM artifacts WHERE artifact_id=?", (self.base.artifact.id,))


class S03_T07_Traceability(unittest.TestCase):
    """[S03-T07] every S03 test ID is declared, mapped to a requirement and implemented."""

    def test_s03_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s03_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S03-")}
        self.assertEqual(mapped, declared, "declared S03 ids and requirement mappings must agree")
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S03-T\d{2})\]", source))
        self.assertEqual(declared, implemented, "every declared S03 id needs a test class that carries it")

    def test_s03_scope_paths_exist(self) -> None:
        """The stage's deliverable paths from the specification are present."""
        for rel in ("src/llm_optimizer/domain", "src/llm_optimizer/ports",
                    "src/llm_optimizer/infrastructure/persistence", "migrations", "tests/unit"):
            with self.subTest(rel=rel):
                self.assertTrue((ROOT / rel).is_dir(), rel)


class S03_T01_CoreStaysPure(unittest.TestCase):
    """[S03-T01] The persistence layer stays stdlib-only (ADR-001, ADR-008)."""

    def test_no_third_party_imports_in_persistence(self) -> None:
        import ast

        banned = {"torch", "transformers", "numpy", "pydantic", "yaml", "requests", "peft", "trl"}
        # Scope: the modules this project authors. Whether a preserved-source tree may sit under
        # src/ at all is a layout rule owned by [S00-T04], which fails if one is ever placed there.
        for path in (ROOT / "src" / "llm_optimizer").rglob("*.py"):
            if "vendor" in path.relative_to(ROOT).parts:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [(node.module or "").split(".")[0]] if node.level == 0 else []
                else:
                    continue
                for name in names:
                    self.assertNotIn(name, banned, f"{path.relative_to(ROOT)} imports {name}")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
