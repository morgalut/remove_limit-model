"""S05 concurrency tests: singleflight, lease fencing, cache invalidation, integrity and eviction.

Test IDs are mapped in configs/requirements/traceability.json ("s05_tests").
Threads share one ledger file; each thread opens its own connection (the ledger connects per call).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.errors import ReasonCode
from llm_optimizer.domain.job import (
    ArtifactIntegrityError,
    CacheClass,
    CacheScope,
    CacheScopeViolation,
    ComputeFailed,
    LedgerStatus,
    StaleLeaseError,
    semantic_key,
)
from llm_optimizer.infrastructure.compute.cache_store import LocalArtifactSink, evict_to_quota
from llm_optimizer.infrastructure.compute.ledger import ComputeLedger
from llm_optimizer.infrastructure.compute.singleflight import FlightRequest, SingleFlight
from llm_optimizer.infrastructure.compute.telemetry import ComputeTelemetry
from llm_optimizer.ports.worker import WorkerOutcome

WORKERS = 8

BASE = {
    "operation": "train.sft", "implementation": "trl_peft@abc1234", "runtime": "linux-x86_64-py312-cpu",
    "inputs": ("sha256:" + "1" * 64,), "config": {"lr": 0.0002}, "schema": 1, "seed": 17,
    "policy": "quality-safety-v1", "evaluation_protocol": None, "authorization_scope": None,
    "hardware_semantics": {"gpu": None},
}


def key(**overrides) -> str:
    return semantic_key(**{**BASE, **overrides})


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s05-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.now = [1_000_000.0]
        self.ledger = ComputeLedger(self.tmp / "ledger.sqlite3", clock=lambda: self.now[0])
        self.sink = LocalArtifactSink(self.tmp / "cache")
        self.telemetry = ComputeTelemetry()

    def flight(self, **kw) -> SingleFlight:
        params = dict(ledger=self.ledger, sink=self.sink, telemetry=self.telemetry,
                      ttl=30.0, poll_interval=0.001, heartbeat=False)
        params.update(kw)
        return SingleFlight(**params)

    def request(self, k: str | None = None, **kw) -> FlightRequest:
        return FlightRequest(key=k or key(), cache_class=kw.pop("cache_class", CacheClass.MODEL_ARTIFACT), **kw)


class S05_T02_SingleFlight(_Fixture):
    """[S05-T02] Concurrent requests for one key cause exactly one execution; waiters reuse it."""

    def test_many_waiters_one_execution(self) -> None:
        req = self.request()
        executions = []
        lock = threading.Lock()
        release = threading.Event()
        barrier = threading.Barrier(WORKERS, timeout=30)
        results: list = [None] * WORKERS

        def compute(_lease):
            with lock:
                executions.append(threading.current_thread().name)
            release.wait(timeout=30)
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=b"the one result")

        def worker(i: int) -> None:
            barrier.wait()
            sf = self.flight()
            try:
                results[i] = ("ok", sf.run(req, compute, owner=f"w{i}"))
            except Exception as exc:  # noqa: BLE001
                results[i] = ("err", exc)

        threads = [threading.Thread(target=worker, args=(i,), name=f"w{i}") for i in range(WORKERS)]
        for t in threads:
            t.start()
        # Let the winner reach compute() and the others settle into waiting, then release.
        threading.Timer(0.3, release.set).start()
        for t in threads:
            t.join(timeout=60)
        for t in threads:
            self.assertFalse(t.is_alive(), f"{t.name} did not finish")

        errors = [v for kind, v in results if kind == "err"]
        self.assertEqual(errors, [], f"no caller may fail: {errors}")
        self.assertEqual(len(executions), 1, f"exactly one execution expected, got {executions}")

        flights = [v for _k, v in results]
        digests = {f.digest for f in flights}
        self.assertEqual(len(digests), 1, "every caller must get the same result digest")
        self.assertEqual(self.sink.read(next(iter(digests))), b"the one result")
        self.assertEqual(sum(f.attempts_by_caller for f in flights), 1)
        self.assertEqual(len([f for f in flights if f.source == "executed"]), 1)
        self.assertEqual(len([f for f in flights if f.source in ("waited", "cached")]), WORKERS - 1)

        entry = self.ledger.peek(req.key, CacheScope.OPTIMIZER)
        self.assertEqual(entry.status, LedgerStatus.SUCCEEDED)
        self.assertEqual(entry.attempts, 1, "waiting must not create extra attempts")

    def test_second_call_is_a_cache_hit(self) -> None:
        req = self.request()
        calls = []

        def compute(_lease):
            calls.append(1)
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=b"result")

        first = self.flight().run(req, compute, owner="w1")
        second = self.flight().run(req, compute, owner="w2")
        self.assertEqual(len(calls), 1, "a completed computation is never repeated")
        self.assertEqual(first.digest, second.digest)
        self.assertEqual(first.source, "executed")
        self.assertEqual(second.source, "cached")
        self.assertEqual(second.attempts_by_caller, 0)
        snap = self.telemetry.snapshot()
        by_class = snap["by_class"][CacheClass.MODEL_ARTIFACT.value]
        self.assertEqual(by_class["hit"], 1)
        self.assertEqual(by_class["miss"], 1)
        self.assertEqual(by_class["hit_rate"], 0.5)
        self.assertEqual(snap["executed_jobs"], 1)

    def test_distinct_keys_execute_independently(self) -> None:
        calls = []

        def compute(_lease):
            calls.append(1)
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=bytes(len(calls)))

        self.flight().run(self.request(key()), compute, owner="w")
        self.flight().run(self.request(key(seed=99)), compute, owner="w")
        self.assertEqual(len(calls), 2, "different keys are different computations")


class S05_T03_LeaseFencing(_Fixture):
    """[S05-T03] A stale or expired worker can never publish a result."""

    def claim(self, owner: str, k: str | None = None, ttl: float = 30.0):
        return self.ledger.claim(k or key(), owner=owner, cache_class=CacheClass.MODEL_ARTIFACT,
                                 scope=CacheScope.OPTIMIZER, requester_scope=CacheScope.OPTIMIZER,
                                 ttl=ttl, max_attempts=3)

    def test_expired_lease_is_reclaimed_with_a_higher_token(self) -> None:
        first = self.claim("slow-worker", ttl=10.0)
        self.assertEqual(first.kind, "won")
        self.now[0] += 11.0  # the lease expires
        second = self.claim("new-worker", ttl=10.0)
        self.assertEqual(second.kind, "won")
        self.assertTrue(second.reclaimed)
        self.assertGreater(second.lease.token, first.lease.token, "fencing tokens strictly increase")
        self.assertEqual(second.lease.attempt, 2)

    def test_stale_worker_cannot_commit_success(self) -> None:
        stale = self.claim("slow-worker", ttl=10.0).lease
        self.now[0] += 11.0
        fresh = self.claim("new-worker", ttl=10.0).lease
        published = self.sink.publish(b"stale result")
        with self.assertRaises(StaleLeaseError):
            self.ledger.commit_success(stale, published.digest, published.size)
        entry = self.ledger.peek(stale.key, CacheScope.OPTIMIZER)
        self.assertEqual(entry.status, LedgerStatus.RUNNING, "the stale commit must not complete the entry")
        self.assertIsNone(entry.result_digest)
        # The current holder can still commit.
        good = self.sink.publish(b"good result")
        self.ledger.commit_success(fresh, good.digest, good.size)
        self.assertEqual(self.ledger.peek(stale.key, CacheScope.OPTIMIZER).result_digest, good.digest)

    def test_stale_worker_cannot_commit_failure_or_heartbeat(self) -> None:
        stale = self.claim("slow-worker", ttl=10.0).lease
        self.now[0] += 11.0
        self.claim("new-worker", ttl=10.0)
        with self.assertRaises(StaleLeaseError):
            self.ledger.commit_failure(stale, ReasonCode.OOM, "late failure")
        self.assertFalse(self.ledger.heartbeat(stale, 10.0), "an expired lease cannot be extended")

    def test_heartbeat_extends_a_live_lease(self) -> None:
        lease = self.claim("worker", ttl=10.0).lease
        self.now[0] += 5.0
        self.assertTrue(self.ledger.heartbeat(lease, 10.0))
        self.now[0] += 6.0  # would have expired without the heartbeat
        entry = self.ledger.peek(lease.key, CacheScope.OPTIMIZER)
        self.assertGreater(entry.lease_expires_at, self.now[0])
        self.assertEqual(self.claim("other").kind, "wait", "a heartbeated lease still blocks others")

    def test_superseded_result_is_not_served(self) -> None:
        """A singleflight caller whose lease was reclaimed follows the winner instead of publishing."""
        stale = self.claim("slow-worker", ttl=10.0).lease
        self.now[0] += 11.0
        winner = self.claim("winner", ttl=30.0).lease
        winning = self.sink.publish(b"winning result")
        self.ledger.commit_success(winner, winning.digest, winning.size)

        sf = self.flight()
        result = sf.run(self.request(stale.key),
                        lambda _l: WorkerOutcome(reason_code=ReasonCode.OK, payload=b"stale"), owner="slow-worker")
        self.assertEqual(result.digest, winning.digest)
        self.assertEqual(result.source, "cached")


class S05_T04_Invalidation(_Fixture):
    """[S05-T04] No reuse across model, config, seed, runtime, policy or access-scope changes."""

    def run_once(self, k: str, payload: bytes, **req_kw):
        return self.flight().run(self.request(k, **req_kw),
                                 lambda _l: WorkerOutcome(reason_code=ReasonCode.OK, payload=payload), owner="w")

    def test_every_dimension_misses(self) -> None:
        self.run_once(key(), b"baseline")
        for label, k in [
            ("different model weights", key(inputs=("sha256:" + "2" * 64,))),
            ("different config", key(config={"lr": 0.0003})),
            ("different seed", key(seed=18)),
            ("different runtime", key(runtime="linux-x86_64-py312-cu124")),
            ("different policy", key(policy="quality-safety-v2")),
            ("different access scope", key(authorization_scope="holdout")),
            ("different implementation commit", key(implementation="trl_peft@def5678")),
        ]:
            with self.subTest(label=label):
                entry = self.ledger.peek(k, CacheScope.OPTIMIZER)
                self.assertIsNone(entry, f"{label} must not hit an existing entry")

    def test_optimizer_cannot_read_evaluator_scope(self) -> None:
        holdout = key(authorization_scope="holdout", evaluation_protocol="sealed-holdout-v1")
        self.run_once(holdout, b"holdout scores", scope=CacheScope.EVALUATOR,
                      requester_scope=CacheScope.EVALUATOR, cache_class=CacheClass.EVALUATION)
        with self.assertRaises(CacheScopeViolation):
            self.ledger.peek(holdout, CacheScope.OPTIMIZER)
        with self.assertRaises(CacheScopeViolation):
            self.ledger.claim(holdout, owner="optimizer", cache_class=CacheClass.EVALUATION,
                              scope=CacheScope.EVALUATOR, requester_scope=CacheScope.OPTIMIZER,
                              ttl=30.0, max_attempts=3)
        # The evaluator itself still reads its own result.
        self.assertEqual(self.ledger.peek(holdout, CacheScope.EVALUATOR).status, LedgerStatus.SUCCEEDED)

    def test_a_key_cannot_change_class_or_scope(self) -> None:
        k = key()
        self.run_once(k, b"result")
        from llm_optimizer.domain.errors import InvariantViolation
        with self.assertRaises(InvariantViolation):
            self.ledger.claim(k, owner="w", cache_class=CacheClass.DELTA, scope=CacheScope.OPTIMIZER,
                              requester_scope=CacheScope.OPTIMIZER, ttl=30.0, max_attempts=3)


class S05_T05_Integrity(_Fixture):
    """[S05-T05] Corrupt cached bytes are never served; a published result is verified before commit."""

    def test_corrupt_cached_result_is_recomputed_not_served(self) -> None:
        req = self.request()
        calls: list[int] = []

        def counting(_lease):
            calls.append(1)
            # A distinct payload per execution, so a served stale result is detectable.
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=f"result {len(calls)}".encode())

        first = self.flight().run(req, counting, owner="w1")
        path = self.sink.path_for(first.digest)
        os.chmod(path, 0o600)
        path.write_bytes(b"corrupted on disk")

        second = self.flight().run(req, counting, owner="w2")
        self.assertEqual(len(calls), 2, "a corrupt entry must be recomputed, never served")
        self.assertNotEqual(second.digest, first.digest)
        self.assertEqual(self.sink.read(second.digest), b"result 2")
        self.assertGreaterEqual(
            self.telemetry.snapshot()["by_class"][CacheClass.MODEL_ARTIFACT.value]["stale"], 1)

    def test_reading_corrupt_bytes_raises(self) -> None:
        published = self.sink.publish(b"payload")
        self.assertTrue(self.sink.verify(published.digest))
        path = self.sink.path_for(published.digest)
        os.chmod(path, 0o600)
        path.write_bytes(b"tampered")
        self.assertFalse(self.sink.verify(published.digest))
        with self.assertRaises(ArtifactIntegrityError):
            self.sink.read(published.digest)

    def test_missing_object_is_not_a_hit(self) -> None:
        published = self.sink.publish(b"payload")
        self.sink.path_for(published.digest).unlink()
        self.assertFalse(self.sink.verify(published.digest))

    def test_publish_is_idempotent(self) -> None:
        a = self.sink.publish(b"same bytes")
        b = self.sink.publish(b"same bytes")
        self.assertEqual(a.digest, b.digest)
        self.assertGreater(a.bytes_written, 0)
        self.assertEqual(b.bytes_written, 0, "an identical verified object is not rewritten")

    def test_failed_work_cannot_carry_a_payload(self) -> None:
        from llm_optimizer.domain.errors import InvariantViolation
        with self.assertRaises(InvariantViolation):
            WorkerOutcome(reason_code=ReasonCode.OOM, payload=b"partial")
        with self.assertRaises(InvariantViolation):
            WorkerOutcome(reason_code=ReasonCode.OK, payload=None)


class S05_T06_FailureAndEviction(_Fixture):
    """[S05-T06] Retryable failures retry under one key; non-retryable fail closed; pinned entries survive."""

    def test_retryable_failure_retries_then_exhausts(self) -> None:
        req = self.request()
        calls: list[int] = []

        def always_oom(_lease):
            calls.append(1)
            return WorkerOutcome(reason_code=ReasonCode.OOM)

        with self.assertRaises(ComputeFailed) as cm:
            self.flight(max_attempts=3).run(req, always_oom, owner="w")
        self.assertEqual(cm.exception.reason, ReasonCode.OOM)
        self.assertEqual(len(calls), 3, "retries are bounded by max_attempts")
        self.assertEqual(self.ledger.peek(req.key, CacheScope.OPTIMIZER).status, LedgerStatus.FAILED)

    def test_retryable_failure_then_success(self) -> None:
        req = self.request()
        calls: list[int] = []

        def flaky(_lease):
            calls.append(1)
            if len(calls) == 1:
                return WorkerOutcome(reason_code=ReasonCode.TIMEOUT)
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=b"recovered")

        result = self.flight().run(req, flaky, owner="w")
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.sink.read(result.digest), b"recovered")

    def test_non_retryable_failure_is_final(self) -> None:
        req = self.request()
        calls: list[int] = []

        def bad(_lease):
            calls.append(1)
            return WorkerOutcome(reason_code=ReasonCode.POLICY_VIOLATION)

        with self.assertRaises(ComputeFailed):
            self.flight().run(req, bad, owner="w")
        self.assertEqual(len(calls), 1, "a non-retryable failure is not retried")
        with self.assertRaises(ComputeFailed):
            self.flight().run(req, bad, owner="w2")
        self.assertEqual(len(calls), 1, "and stays failed for later callers")

    def test_worker_crash_is_recorded_and_raised(self) -> None:
        req = self.request()

        def crash(_lease):
            raise RuntimeError("worker segfault surrogate")

        with self.assertRaises(ComputeFailed):
            self.flight().run(req, crash, owner="w")
        entry = self.ledger.peek(req.key, CacheScope.OPTIMIZER)
        self.assertEqual(entry.status, LedgerStatus.FAILED)
        self.assertIn("worker raised RuntimeError", json.dumps(self.ledger.events(req.key)))

    def test_eviction_respects_pinned_entries(self) -> None:
        keys = []
        for i in range(4):
            k = key(seed=i)
            self.now[0] += 10.0  # distinct last_access so LRU order is deterministic
            self.flight().run(self.request(k),
                              lambda _l, i=i: WorkerOutcome(reason_code=ReasonCode.OK,
                                                            payload=bytes([i]) * 1000), owner="w")
            keys.append(k)
        self.ledger.set_pinned(keys[0], True)  # the least recently used entry is pinned

        report = evict_to_quota(self.ledger, self.sink, quota_bytes=2000)
        self.assertNotIn(keys[0], report.evicted_keys, "a pinned artifact is never evicted")
        self.assertIn(keys[1], report.evicted_keys, "the next least-recently-used entry goes first")
        self.assertGreater(report.bytes_freed, 0)
        self.assertEqual(report.pinned_bytes, 1000)
        self.assertLessEqual(report.used_bytes_after, 2000)
        self.assertTrue(self.sink.verify(self.ledger.peek(keys[0], CacheScope.OPTIMIZER).result_digest),
                        "the pinned object's bytes are still present")

    def test_evicted_entry_recomputes_under_the_same_key(self) -> None:
        req = self.request()
        calls: list[int] = []

        def compute(_lease):
            calls.append(1)
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=b"payload" * 100)

        self.flight().run(req, compute, owner="w")
        evict_to_quota(self.ledger, self.sink, quota_bytes=0)
        self.assertEqual(self.ledger.peek(req.key, CacheScope.OPTIMIZER).status, LedgerStatus.EVICTED)
        again = self.flight().run(req, compute, owner="w")
        self.assertEqual(len(calls), 2, "an evicted result is recomputed, not served")
        self.assertEqual(self.ledger.peek(req.key, CacheScope.OPTIMIZER).status, LedgerStatus.SUCCEEDED)
        self.assertTrue(self.sink.verify(again.digest))

    def test_shared_digest_is_deleted_only_when_unreferenced(self) -> None:
        """Two keys whose results are byte-identical share one blob; it survives the first eviction."""
        same = b"identical payload"
        k1, k2 = key(seed=1), key(seed=2)
        for k in (k1, k2):
            self.now[0] += 10.0
            self.flight().run(self.request(k),
                              lambda _l: WorkerOutcome(reason_code=ReasonCode.OK, payload=same), owner="w")
        digest = self.ledger.peek(k1, CacheScope.OPTIMIZER).result_digest
        self.assertEqual(digest, self.ledger.peek(k2, CacheScope.OPTIMIZER).result_digest)

        self.ledger.mark_evicted(k1)
        self.assertTrue(self.ledger.digest_referenced(digest), "still referenced by the other key")
        self.assertTrue(self.sink.verify(digest))
        self.ledger.mark_evicted(k2)
        self.assertFalse(self.ledger.digest_referenced(digest))


class S05_T06_CacheOnOffEquivalence(_Fixture):
    """[S05-T06] Results are identical with the cache on and off; only execution counts differ."""

    def test_same_result_with_and_without_cache(self) -> None:
        def compute_payload(seed: int) -> bytes:
            return json.dumps({"seed": seed, "loss": 0.125}, sort_keys=True).encode()

        # Cache off: execute directly, publish, never consult the ledger.
        off_digests, off_calls = [], []
        for _ in range(3):
            off_calls.append(1)
            off_digests.append(self.sink.publish(compute_payload(17)).digest)

        # Cache on: the same computation through the singleflight.
        on_calls: list[int] = []

        def compute(_lease):
            on_calls.append(1)
            return WorkerOutcome(reason_code=ReasonCode.OK, payload=compute_payload(17))

        on_digests = [self.flight().run(self.request(), compute, owner=f"w{i}").digest for i in range(3)]

        self.assertEqual(len(set(off_digests)), 1)
        self.assertEqual(set(on_digests), set(off_digests), "the cache must not change the result")
        self.assertEqual(len(off_calls), 3, "without the cache the work runs every time")
        self.assertEqual(len(on_calls), 1, "with the cache it runs once")
        self.assertEqual(self.sink.read(on_digests[0]), compute_payload(17))


class S05_T07_TraceabilityScope(unittest.TestCase):
    """[S05-T07] The stage's deliverable paths from the specification exist."""

    def test_scope_paths_exist(self) -> None:
        for rel in ("src/llm_optimizer/infrastructure/compute", "schemas/job.json", "tests/concurrency"):
            with self.subTest(rel=rel):
                self.assertTrue((ROOT / rel).exists(), rel)

    def test_cache_classes_cover_the_spec_table(self) -> None:
        expected = {"model_artifact", "prepared_dataset", "teacher_outputs", "activations",
                    "kv_prefix", "evaluation", "delta"}
        self.assertTrue(expected.issubset({c.value for c in CacheClass}))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
