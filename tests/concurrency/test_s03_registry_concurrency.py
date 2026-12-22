"""S03 concurrency tests: single-writer registry, compare-and-swap promotion, duplicate imports.

Test IDs are mapped in configs/requirements/traceability.json ("s03_tests").
Each thread owns its own ``SqliteRegistry`` (one connection per thread, as the adapter documents).
"""

from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.registry import (
    DEFAULT_POINTER,
    Approval,
    ApprovalDecision,
    PromotionRejected,
    StaleGenerationError,
)
from llm_optimizer.infrastructure.persistence.cas import ContentAddressedStore
from llm_optimizer.infrastructure.persistence.sqlite import SqliteRegistry
from llm_optimizer.application.register_artifact import RegisterArtifact

MIGRATIONS = ROOT / "migrations"
WORKERS = 8


def run_threads(fn, n: int = WORKERS) -> list:
    """Run ``fn(i)`` in ``n`` threads released together; return [(ok, value_or_exception)]."""
    start = threading.Barrier(n)
    results: list = [None] * n

    def wrapper(i: int) -> None:
        start.wait(timeout=30)
        try:
            results[i] = (True, fn(i))
        except Exception as exc:  # noqa: BLE001 - the point is to classify failures
            results[i] = (False, exc)

    threads = [threading.Thread(target=wrapper, args=(i,), name=f"w{i}") for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    for t in threads:
        assert not t.is_alive(), f"thread {t.name} did not finish (possible deadlock)"
    return results


class S03_T04_ConcurrentPromotion(unittest.TestCase):
    """[S03-T04] Exactly one of several concurrent promotions with the same expected generation wins."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s03c-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.db = self.tmp / "registry.sqlite3"
        self.store = ContentAddressedStore(self.tmp / "store")
        self.registry = SqliteRegistry(self.db, migrations_dir=MIGRATIONS)
        self.addCleanup(self.registry.close)

        svc = RegisterArtifact(self.store, self.registry, actor="setup")
        self.base = self._make(svc, b"base")
        self.candidates = [self._make(svc, f"cand-{i}".encode()) for i in range(WORKERS)]
        self.registry.initialize_pointer(DEFAULT_POINTER, self.base, actor="setup")
        for i, cid in enumerate(self.candidates):
            self.registry.record_approval(
                Approval(approval_id=f"apr-{i}", candidate_id=cid, approver="owner",
                         decision=ApprovalDecision.APPROVED,
                         gates_evidence_ref=f"evidence/S07/gates-{i}.json#sha256:abc",
                         policy_id="quality-safety-v1"), actor="owner")

    def _make(self, svc: RegisterArtifact, payload: bytes) -> str:
        src = self.tmp / f"src-{payload.decode()}"
        src.mkdir()
        (src / "w.safetensors").write_bytes(payload)
        return svc.execute(src, "model", name=payload.decode()).artifact.id

    def test_exactly_one_promotion_wins(self) -> None:
        def promote(i: int):
            with SqliteRegistry(self.db, migrations_dir=MIGRATIONS, run_migrations=False) as reg:
                return reg.promote(DEFAULT_POINTER, self.candidates[i], 1, f"apr-{i}", actor=f"w{i}")

        results = run_threads(promote)
        winners = [v for ok, v in results if ok]
        losers = [v for ok, v in results if not ok]
        self.assertEqual(len(winners), 1, f"expected one winner, got {len(winners)}: {losers}")
        for exc in losers:
            self.assertIsInstance(exc, (StaleGenerationError, PromotionRejected, sqlite3.OperationalError),
                                  f"unexpected failure mode: {exc!r}")

        pointer = self.registry.active_pointer(DEFAULT_POINTER)
        self.assertEqual(pointer.generation, 2, "the pointer advances exactly one generation")
        self.assertEqual(pointer.artifact_id, winners[0].artifact_id)
        history = self.registry.pointer_history(DEFAULT_POINTER)
        self.assertEqual([h.new_generation for h in history], [1, 2], "no second promotion may be recorded")
        self.assertEqual(self.registry.verify_audit_chain(), [],
                         "concurrent writers must not interleave the audit hash chain")

    def test_concurrent_identical_promotions_do_not_double_apply(self) -> None:
        """Same candidate and the same approval from every thread: one promotion, no duplicate rows."""
        cand = self.candidates[0]

        def promote(_i: int):
            with SqliteRegistry(self.db, migrations_dir=MIGRATIONS, run_migrations=False) as reg:
                return reg.promote(DEFAULT_POINTER, cand, 1, "apr-0", actor="retry")

        results = run_threads(promote)
        self.assertEqual(len([1 for ok, _ in results if ok]), 1)
        self.assertEqual(self.registry.active_pointer(DEFAULT_POINTER).generation, 2)
        rows = self.registry.conn.execute("SELECT count(*) FROM promotions WHERE approval_id='apr-0'").fetchone()[0]
        self.assertEqual(rows, 1, "an approval may back at most one promotion")


class S03_T04_ConcurrentImport(unittest.TestCase):
    """[S03-T04] Concurrent duplicate imports publish one object and register one row."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s03i-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.db = self.tmp / "registry.sqlite3"
        self.store = ContentAddressedStore(self.tmp / "store")
        self.registry = SqliteRegistry(self.db, migrations_dir=MIGRATIONS)
        self.addCleanup(self.registry.close)
        self.sources = []
        for i in range(WORKERS):
            src = self.tmp / f"src-{i}"
            src.mkdir()
            (src / "config.json").write_bytes(b'{"same":"content"}')
            (src / "w.safetensors").write_bytes(b"\x01\x02\x03" * 100)
            self.sources.append(src)

    def test_duplicate_imports_converge_on_one_object(self) -> None:
        results = run_threads(lambda i: self.store.import_path(self.sources[i], "model"))
        failures = [v for ok, v in results if not ok]
        self.assertEqual(failures, [], f"no importer may fail: {failures}")
        stored = [v for _ok, v in results]
        digests = {s.digest for s in stored}
        self.assertEqual(len(digests), 1, "identical content must yield one digest")
        self.assertEqual(len([s for s in stored if s.created]), 1, "exactly one importer publishes")
        self.assertEqual(self.store.list_digests(), sorted(digests))
        self.assertEqual(self.store.verify(next(iter(digests))).digest, next(iter(digests)))
        self.assertEqual(list(self.store.tmp_dir.iterdir()), [], "no staging directory may be left behind")

    def test_concurrent_registration_creates_one_row(self) -> None:
        def register(i: int):
            with SqliteRegistry(self.db, migrations_dir=MIGRATIONS, run_migrations=False) as reg:
                return RegisterArtifact(self.store, reg, actor=f"w{i}").execute(self.sources[i], "model")

        results = run_threads(register)
        failures = [v for ok, v in results if not ok]
        self.assertEqual(failures, [], f"registration must be idempotent, not racy: {failures}")
        created = [r for _ok, r in results if r.created]
        self.assertEqual(len(created), 1, "exactly one registration creates the row")
        ids = {r.artifact.id for _ok, r in results}
        self.assertEqual(len(ids), 1)
        self.assertEqual(len(self.registry.artifact_digests()), 1)
        self.assertEqual(self.registry.verify_audit_chain(), [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
