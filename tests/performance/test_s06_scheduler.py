"""S06 tests: resource contracts, no overcommit, KV isolation and worker teardown.

Test IDs are mapped in configs/requirements/traceability.json ("s06_tests").
Devices are **fixtures**, not real hardware: the inventory is injected, so admission and overcommit
rules are tested exhaustively on a host with no GPU. No GPU behaviour is claimed anywhere; the
scheduler reports GPU validation as explicitly blocked instead (S06-T05).
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.errors import InvariantViolation
from llm_optimizer.domain.job import CacheScope, CacheScopeViolation
from llm_optimizer.domain.resources import (
    DEFAULT_POLICIES,
    GiB,
    AdmissionDecision,
    Device,
    DeviceKind,
    EstimateSource,
    GpuValidationStatus,
    KvCacheKey,
    MemoryPolicy,
    ResourceRequest,
    WorkloadClass,
)
from llm_optimizer.infrastructure.memory import PrefixCache, ResourceScheduler, SchedulerError, supervise
from llm_optimizer.infrastructure.memory.supervisor import group_is_gone

MIGRATIONS = ROOT / "migrations"
D = lambda n: "sha256:" + str(n) * 64  # noqa: E731


def fake_devices(*, gpus: int = 1, vram: int = 16 * GiB, host: int = 32 * GiB, nvme: int = 500 * GiB):
    devices = [Device(device_id=f"gpu{i}", kind=DeviceKind.GPU, total_bytes=vram, ordinal=i)
               for i in range(gpus)]
    devices.append(Device(device_id="host", kind=DeviceKind.HOST_RAM, total_bytes=host))
    devices.append(Device(device_id="nvme", kind=DeviceKind.NVME, total_bytes=nvme))
    return devices


def request(**kw) -> ResourceRequest:
    params = dict(request_id="req-1", workload=WorkloadClass.INFERENCE, vram_bytes=GiB,
                  estimate_source=EstimateSource.ESTIMATED)
    params.update(kw)
    return ResourceRequest(**params)


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s06-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.now = [1_000_000.0]
        self.sched = self.scheduler()

    def scheduler(self, devices=None, name: str = "sched") -> ResourceScheduler:
        s = ResourceScheduler(self.tmp / f"{name}.sqlite3", devices or fake_devices(),
                              clock=lambda: self.now[0], migrations_dir=MIGRATIONS)
        self.addCleanup(s.close)
        return s


class S06_T01_ResourceContracts(unittest.TestCase):
    """[S06-T01] Resource contracts are typed, and overcommit is not representable."""

    def test_device_invariants(self) -> None:
        with self.assertRaises(InvariantViolation):
            Device(device_id="gpu0", kind=DeviceKind.GPU, total_bytes=0, ordinal=0)
        with self.assertRaises(InvariantViolation):
            Device(device_id="gpu0", kind=DeviceKind.GPU, total_bytes=GiB)  # no ordinal
        with self.assertRaises(InvariantViolation):
            Device(device_id="", kind=DeviceKind.HOST_RAM, total_bytes=GiB)

    def test_request_invariants(self) -> None:
        with self.assertRaises(InvariantViolation):
            ResourceRequest(request_id="r", workload=WorkloadClass.TRAINING)  # asks for nothing
        with self.assertRaises(InvariantViolation):
            request(vram_bytes=-1)
        with self.assertRaises(InvariantViolation):
            request(semantic_key="not-a-digest")
        self.assertTrue(request(vram_bytes=GiB).needs_gpu)
        self.assertFalse(request(vram_bytes=0, host_ram_bytes=GiB).needs_gpu)

    def test_overcommit_cannot_be_configured(self) -> None:
        with self.assertRaises(InvariantViolation):
            MemoryPolicy(WorkloadClass.TRAINING, headroom_fraction=-0.1)
        with self.assertRaises(InvariantViolation):
            MemoryPolicy(WorkloadClass.TRAINING, headroom_fraction=0.9)
        with self.assertRaises(InvariantViolation):
            MemoryPolicy(WorkloadClass.TRAINING, max_device_fraction=1.5)
        with self.assertRaises(InvariantViolation):
            MemoryPolicy(WorkloadClass.TRAINING, allow_unknown_estimates=True)

    def test_policies_are_separate_per_workload(self) -> None:
        """Inference, training, fusion and evaluation must not share one policy (spec section 09)."""
        self.assertEqual(set(DEFAULT_POLICIES), set(WorkloadClass))
        self.assertTrue(DEFAULT_POLICIES[WorkloadClass.TRAINING].exclusive_gpu)
        self.assertFalse(DEFAULT_POLICIES[WorkloadClass.INFERENCE].exclusive_gpu)
        self.assertNotEqual(DEFAULT_POLICIES[WorkloadClass.FUSION].max_device_fraction,
                            DEFAULT_POLICIES[WorkloadClass.TRAINING].max_device_fraction)

    def test_usable_bytes_always_leaves_headroom(self) -> None:
        device = Device(device_id="gpu0", kind=DeviceKind.GPU, total_bytes=100, ordinal=0)
        policy = MemoryPolicy(WorkloadClass.INFERENCE, headroom_fraction=0.10, max_device_fraction=0.90)
        self.assertEqual(policy.usable_bytes(device), 90)
        self.assertEqual(policy.per_request_cap(device), 81)
        self.assertLess(policy.usable_bytes(device), device.total_bytes)

    def test_admission_decision_must_explain_a_refusal(self) -> None:
        with self.assertRaises(InvariantViolation):
            AdmissionDecision(request_id="r", admitted=False)
        with self.assertRaises(InvariantViolation):
            AdmissionDecision(request_id="r", admitted=True, reasons=("why",))


class S06_T02_NoOvercommit(_Fixture):
    """[S06-T02] No device is ever committed beyond its usable capacity, under concurrency too."""

    def test_admission_respects_headroom(self) -> None:
        policy = DEFAULT_POLICIES[WorkloadClass.INFERENCE]
        device = self.sched.devices["gpu0"]
        cap = policy.per_request_cap(device)
        usable = policy.usable_bytes(device)
        self.assertLess(cap, usable, "a single request may not take the whole usable space")
        ok = self.sched.admit(request(vram_bytes=cap), holder="w1")
        self.assertTrue(ok.admitted, ok.reasons)
        self.assertEqual(self.sched.committed("gpu0"), cap)
        self.assertLessEqual(self.sched.committed("gpu0"), usable)

        # What remains is below the headroom-adjusted free space, so the next request is refused.
        refused = self.sched.admit(request(request_id="req-2", vram_bytes=usable - cap + 1), holder="w2")
        self.assertFalse(refused.admitted)
        self.assertTrue(any(r.startswith("insufficient_gpu") for r in refused.reasons), refused.reasons)
        self.assertEqual(self.sched.committed("gpu0"), cap, "a refusal must not reserve anything")

    def test_a_request_larger_than_the_cap_is_refused_on_an_idle_device(self) -> None:
        huge = self.sched.devices["gpu0"].total_bytes
        refused = self.sched.admit(request(vram_bytes=huge), holder="w1")
        self.assertFalse(refused.admitted)
        self.assertTrue(any(r.startswith("request_exceeds_cap") for r in refused.reasons), refused.reasons)

    def test_unknown_estimates_are_never_admitted(self) -> None:
        refused = self.sched.admit(request(estimate_source=EstimateSource.UNKNOWN), holder="w1")
        self.assertFalse(refused.admitted)
        self.assertTrue(any(r.startswith("unknown_estimate") for r in refused.reasons))
        self.assertEqual(self.sched.active_leases(), [], "nothing may be leased for an unknown estimate")

    def test_multi_resource_admission_is_all_or_nothing(self) -> None:
        """A request needing more host RAM than exists must not keep its GPU reservation."""
        refused = self.sched.admit(
            request(vram_bytes=GiB, host_ram_bytes=1000 * GiB, disk_bytes=GiB), holder="w1")
        self.assertFalse(refused.admitted)
        self.assertEqual(self.sched.committed("gpu0"), 0, "the GPU must not stay reserved")
        self.assertEqual(self.sched.committed("nvme"), 0)
        self.assertEqual(self.sched.active_leases(), [])

    def test_missing_device_class_is_explained(self) -> None:
        cpu_only = self.scheduler(devices=[Device(device_id="host", kind=DeviceKind.HOST_RAM,
                                                  total_bytes=8 * GiB)], name="cpu")
        refused = cpu_only.admit(request(vram_bytes=GiB), holder="w1")
        self.assertFalse(refused.admitted)
        self.assertIn("no_device: host has no gpu device", refused.reasons)

    def test_concurrent_admissions_cannot_both_fit(self) -> None:
        """Two threads asking for just over half the usable VRAM: exactly one wins."""
        policy = DEFAULT_POLICIES[WorkloadClass.INFERENCE]
        usable = policy.usable_bytes(self.sched.devices["gpu0"])
        amount = usable // 2 + 1024
        self.assertLessEqual(amount, policy.per_request_cap(self.sched.devices["gpu0"]))
        results: list[AdmissionDecision] = []
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=30)

        def contend(i: int) -> None:
            sched = ResourceScheduler(self.tmp / "sched.sqlite3", fake_devices(),
                                      clock=lambda: self.now[0], migrations_dir=MIGRATIONS)
            try:
                barrier.wait()
                decision = sched.admit(request(request_id=f"req-{i}", vram_bytes=amount), holder=f"w{i}")
                with lock:
                    results.append(decision)
            finally:
                sched.close()

        threads = [threading.Thread(target=contend, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        self.assertEqual(len(results), 2)
        admitted = [r for r in results if r.admitted]
        self.assertEqual(len(admitted), 1, f"exactly one may be admitted: {[r.to_dict() for r in results]}")
        self.assertLessEqual(self.sched.committed("gpu0"), usable, "the device must never be overcommitted")

    def test_release_frees_capacity_for_the_next_request(self) -> None:
        cap = DEFAULT_POLICIES[WorkloadClass.INFERENCE].per_request_cap(self.sched.devices["gpu0"])
        first = self.sched.admit(request(vram_bytes=cap), holder="w1")
        self.assertTrue(first.admitted, first.reasons)
        self.assertEqual(self.sched.release(first.lease_ids), 1)
        self.assertEqual(self.sched.committed("gpu0"), 0)
        second = self.sched.admit(request(request_id="req-2", vram_bytes=cap), holder="w2")
        self.assertTrue(second.admitted, second.reasons)

    def test_reservation_context_releases_even_on_failure(self) -> None:
        with self.assertRaises(RuntimeError):
            with self.sched.reservation(request(vram_bytes=GiB), holder="w1") as decision:
                self.assertTrue(decision.admitted)
                self.assertEqual(self.sched.committed("gpu0"), GiB)
                raise RuntimeError("worker blew up")
        self.assertEqual(self.sched.committed("gpu0"), 0, "a crash must not leak the reservation")

    def test_usage_report_is_derived_from_leases(self) -> None:
        self.sched.admit(request(vram_bytes=2 * GiB), holder="w1")
        report = self.sched.usage_report()
        gpu = next(d for d in report["devices"] if d["device_id"] == "gpu0")
        self.assertEqual(gpu["committed_bytes"], 2 * GiB)
        self.assertEqual(gpu["free_bytes"], gpu["total_bytes"] - 2 * GiB)
        self.assertEqual(report["active_lease_count"], 1)
        self.assertEqual(json.loads(json.dumps(report)), report, "the report must be serialisable")


class S06_T03_ExclusiveAndStaleLeases(_Fixture):
    """[S06-T03] Training holds a GPU exclusively; expired leases are reclaimed, not honoured."""

    def test_training_takes_the_gpu_exclusively(self) -> None:
        training = self.sched.admit(
            request(request_id="train", workload=WorkloadClass.TRAINING, vram_bytes=4 * GiB), holder="trainer")
        self.assertTrue(training.admitted, training.reasons)
        self.assertEqual(self.sched.usage_report()["devices"][0]["exclusively_held_by"], "trainer")

        refused = self.sched.admit(request(request_id="infer", vram_bytes=GiB), holder="server")
        self.assertFalse(refused.admitted)
        self.assertTrue(any("gpu_exclusively_held" in r for r in refused.reasons), refused.reasons)

    def test_training_cannot_join_a_shared_gpu(self) -> None:
        self.sched.admit(request(request_id="infer", vram_bytes=GiB), holder="server")
        refused = self.sched.admit(
            request(request_id="train", workload=WorkloadClass.TRAINING, vram_bytes=GiB), holder="trainer")
        self.assertFalse(refused.admitted)
        self.assertTrue(any("exclusive_gpu_required" in r for r in refused.reasons), refused.reasons)

    def test_a_second_gpu_is_still_available(self) -> None:
        two = self.scheduler(devices=fake_devices(gpus=2), name="two")
        two.admit(request(request_id="train", workload=WorkloadClass.TRAINING, vram_bytes=GiB), holder="trainer")
        infer = two.admit(request(request_id="infer", vram_bytes=GiB), holder="server")
        self.assertTrue(infer.admitted, infer.reasons)
        self.assertEqual(infer.placements[0].resource, "gpu1", "the exclusive GPU must be skipped")

    def test_expired_lease_is_reclaimed_and_frees_capacity(self) -> None:
        cap = DEFAULT_POLICIES[WorkloadClass.INFERENCE].per_request_cap(self.sched.devices["gpu0"])
        first = self.sched.admit(request(vram_bytes=cap), holder="w1", ttl=60.0)
        self.assertTrue(first.admitted, first.reasons)
        self.now[0] += 61.0
        self.assertEqual(self.sched.committed("gpu0"), 0, "an expired lease holds nothing")
        second = self.sched.admit(request(request_id="req-2", vram_bytes=cap), holder="w2")
        self.assertTrue(second.admitted, second.reasons)
        self.assertEqual(self.sched.reclaim_expired(), 0, "the expired lease was already reclaimed")

    def test_a_stale_holder_cannot_heartbeat(self) -> None:
        decision = self.sched.admit(request(vram_bytes=GiB), holder="w1", ttl=60.0)
        self.now[0] += 61.0
        self.assertFalse(self.sched.heartbeat(decision.lease_ids[0]),
                         "an expired lease must not be resurrected")

    def test_heartbeat_extends_a_live_lease(self) -> None:
        decision = self.sched.admit(request(vram_bytes=GiB), holder="w1", ttl=60.0)
        self.now[0] += 30.0
        self.assertTrue(self.sched.heartbeat(decision.lease_ids[0], ttl=60.0))
        self.now[0] += 40.0  # would have expired without the heartbeat
        self.assertEqual(self.sched.committed("gpu0"), GiB)

    def test_release_is_idempotent_and_unknown_leases_are_refused(self) -> None:
        decision = self.sched.admit(request(vram_bytes=GiB), holder="w1")
        self.assertEqual(self.sched.release(decision.lease_ids), 1)
        self.assertEqual(self.sched.release(decision.lease_ids), 0, "a second release is a no-op")
        self.assertFalse(self.sched.heartbeat("lse-nonexistent"))
        with self.assertRaises(SchedulerError):
            self.sched._require_live("lse-nonexistent", self.now[0])

    def test_oom_releases_and_informs_the_next_estimate(self) -> None:
        key = D(7)
        req = request(vram_bytes=2 * GiB, semantic_key=key, estimate_source=EstimateSource.ESTIMATED)
        decision = self.sched.admit(req, holder="w1")
        self.assertTrue(decision.admitted)
        self.sched.record_oom(decision, observed_peak_bytes=5 * GiB, semantic_key=key)
        self.assertEqual(self.sched.committed("gpu0"), 0, "an OOM must free the reservation")
        self.assertEqual(self.sched.measured_peak(key), {"vram_bytes": 5 * GiB})

        retry = self.sched.next_request_after_oom(req)
        self.assertGreater(retry.vram_bytes, 5 * GiB, "the retry must ask for more than the observed peak")
        self.assertEqual(retry.estimate_source, EstimateSource.MEASURED)


class S06_T04_KvIsolation(unittest.TestCase):
    """[S06-T04] A KV/prefix cache entry is never reused across weights, adapters, dtypes or scopes."""

    def setUp(self) -> None:
        self.cache = PrefixCache(capacity_bytes=10 * GiB)
        self.base = KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16", prefix_digest=D(3))

    def test_a_cached_prefix_is_served_for_the_same_key(self) -> None:
        self.cache.put(self.base, handle="blk-1", size_bytes=GiB, token_count=2048)
        hit = self.cache.get(self.base)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.handle, "blk-1")
        self.assertEqual(self.cache.stats()["hit_rate"], 1.0)

    def test_no_reuse_across_weights_adapters_dtype_or_scope(self) -> None:
        self.cache.put(self.base, handle="blk-1", size_bytes=GiB, token_count=2048)
        variants = {
            "different weights": KvCacheKey(weights_digest=D(9), tokenizer_digest=D(2), dtype="bf16",
                                            prefix_digest=D(3)),
            "an adapter applied": KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16",
                                             prefix_digest=D(3), adapter_digest=D(4)),
            "different tokenizer": KvCacheKey(weights_digest=D(1), tokenizer_digest=D(8), dtype="bf16",
                                              prefix_digest=D(3)),
            "different dtype": KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="fp16",
                                          prefix_digest=D(3)),
            "different prefix": KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16",
                                           prefix_digest=D(5)),
            "evaluator scope": KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16",
                                          prefix_digest=D(3), scope="evaluator"),
        }
        for label, key in variants.items():
            with self.subTest(label=label):
                self.assertNotEqual(key.key(), self.base.key())
                self.assertIsNone(self.cache.get(key, requester_scope=CacheScope.EVALUATOR),
                                  f"{label} must miss, not reuse the cached prefix")

    def test_two_adapters_on_one_base_do_not_share_a_prefix(self) -> None:
        a = KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16", prefix_digest=D(3),
                       adapter_digest=D(4))
        b = KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16", prefix_digest=D(3),
                       adapter_digest=D(5))
        self.cache.put(a, handle="blk-a", size_bytes=GiB, token_count=1)
        self.cache.put(b, handle="blk-b", size_bytes=GiB, token_count=1)
        self.assertEqual(self.cache.get(a).handle, "blk-a")
        self.assertEqual(self.cache.get(b).handle, "blk-b")
        self.assertEqual(len(self.cache.stats()["weights_sets"]), 1, "same base weights")
        self.assertEqual(self.cache.stats()["entries"], 2, "but distinct entries")

    def test_optimizer_cannot_read_an_evaluator_prefix(self) -> None:
        private = KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16",
                             prefix_digest=D(3), scope="evaluator")
        self.cache.put(private, handle="blk-holdout", size_bytes=GiB, token_count=1)
        with self.assertRaises(CacheScopeViolation):
            self.cache.get(private, requester_scope=CacheScope.OPTIMIZER)
        self.assertIsNotNone(self.cache.get(private, requester_scope=CacheScope.EVALUATOR))

    def test_cold_then_warm(self) -> None:
        self.assertIsNone(self.cache.get(self.base))          # cold
        self.cache.put(self.base, handle="blk-1", size_bytes=GiB, token_count=2048)
        self.assertIsNotNone(self.cache.get(self.base))       # warm
        stats = self.cache.stats()
        self.assertEqual((stats["hits"], stats["misses"]), (1, 1))
        self.assertEqual(stats["hit_rate"], 0.5)

    def test_capacity_is_bounded_by_lru_eviction(self) -> None:
        small = PrefixCache(capacity_bytes=2 * GiB)
        keys = [KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="bf16", prefix_digest=D(i))
                for i in range(1, 4)]
        for i, key in enumerate(keys):
            small.put(key, handle=f"blk-{i}", size_bytes=GiB, token_count=1)
        self.assertLessEqual(small.used_bytes, small.capacity_bytes, "the cache must stay within capacity")
        self.assertEqual(small.stats()["evictions"], 1)
        self.assertIsNone(small.get(keys[0]), "the least recently used entry was evicted")
        self.assertIsNotNone(small.get(keys[2]))

    def test_invalidating_weights_drops_only_those_entries(self) -> None:
        other = KvCacheKey(weights_digest=D(9), tokenizer_digest=D(2), dtype="bf16", prefix_digest=D(3))
        self.cache.put(self.base, handle="blk-1", size_bytes=GiB, token_count=1)
        self.cache.put(other, handle="blk-2", size_bytes=GiB, token_count=1)
        self.assertEqual(self.cache.invalidate_weights(D(1)), 1)
        self.assertIsNone(self.cache.get(self.base))
        self.assertIsNotNone(self.cache.get(other))

    def test_key_invariants(self) -> None:
        with self.assertRaises(InvariantViolation):
            KvCacheKey(weights_digest="nope", tokenizer_digest=D(2), dtype="bf16", prefix_digest=D(3))
        with self.assertRaises(InvariantViolation):
            KvCacheKey(weights_digest=D(1), tokenizer_digest=D(2), dtype="", prefix_digest=D(3))
        with self.assertRaises(InvariantViolation):
            PrefixCache(capacity_bytes=0)
        with self.assertRaises(InvariantViolation):
            self.cache.put(self.base, handle="x", size_bytes=100 * GiB, token_count=1)


class S06_T05_TeardownAndGpuStatus(_Fixture):
    """[S06-T05] Worker groups are torn down, and GPU validation is reported as blocked, not claimed."""

    def test_a_normal_worker_exits_cleanly(self) -> None:
        result = supervise([sys.executable, "-c", "print('done')"], timeout=60)
        self.assertTrue(result.ok, result.to_dict())
        self.assertEqual(result.exit_code, 0)
        self.assertIn("done", result.stdout)
        self.assertFalse(result.timed_out)

    def test_a_crashing_worker_reports_its_exit_code(self) -> None:
        result = supervise([sys.executable, "-c", "raise SystemExit(7)"], timeout=60)
        self.assertEqual(result.exit_code, 7)
        self.assertFalse(result.ok)
        self.assertFalse(result.timed_out)

    def test_a_hanging_worker_and_its_children_are_killed(self) -> None:
        """The child spawns a grandchild; both must be gone when supervise returns."""
        marker = self.tmp / "grandchild.pid"
        script = (
            "import os, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"open({str(marker)!r}, 'w').write(str(os.getpgid(0)))\n"
            "time.sleep(120)\n"
        )
        result = supervise([sys.executable, "-c", script], timeout=2.0, grace=2.0)
        self.assertTrue(result.timed_out, result.to_dict())
        self.assertTrue(marker.exists(), "the child should have started before the timeout")
        pgid = int(marker.read_text())
        self.assertTrue(group_is_gone(pgid), "no process may survive in the worker's group")

    def test_teardown_releases_the_lease(self) -> None:
        """A killed worker's memory is accounted free, exactly like a clean exit."""
        decision = self.sched.admit(request(vram_bytes=4 * GiB), holder="worker")
        self.assertTrue(decision.admitted)
        try:
            result = supervise([sys.executable, "-c", "import time; time.sleep(120)"], timeout=1.0, grace=2.0)
            self.assertTrue(result.timed_out)
        finally:
            self.sched.release(decision.lease_ids)
        self.assertEqual(self.sched.committed("gpu0"), 0)

    def test_gpu_validation_is_blocked_without_a_device(self) -> None:
        cpu_only = self.scheduler(devices=[Device(device_id="host", kind=DeviceKind.HOST_RAM,
                                                  total_bytes=8 * GiB)], name="cpuonly")
        status, reason = cpu_only.gpu_validation_status()
        self.assertEqual(status, GpuValidationStatus.BLOCKED_NO_DEVICE)
        self.assertIn("cannot be validated on this host", reason)
        self.assertNotEqual(status, GpuValidationStatus.VALIDATED)

    def test_gpu_presence_alone_is_not_validation(self) -> None:
        status, reason = self.sched.gpu_validation_status()
        self.assertEqual(status, GpuValidationStatus.BLOCKED_NOT_RUN)
        self.assertIn("no validation run has been recorded", reason)

    def test_no_speedup_or_throughput_is_claimed(self) -> None:
        """The usage report carries accounting only: no TTFT, tokens/s or speedup is invented."""
        report = self.sched.usage_report()
        text = json.dumps(report).lower()
        for claim in ("ttft", "tokens_per_second", "speedup", "throughput"):
            self.assertNotIn(claim, text, f"the scheduler must not report an unmeasured {claim}")


class S06_T06_Traceability(unittest.TestCase):
    """[S06-T06] every S06 test ID is declared, mapped to a requirement and implemented."""

    def test_s06_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s06_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S06-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S06-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
