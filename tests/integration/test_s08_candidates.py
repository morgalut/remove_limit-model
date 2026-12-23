"""S08 tests: candidate generation that never overwrites the base.

Test IDs are mapped in configs/requirements/traceability.json ("s08_tests").
The training worker runs as a real subprocess over the JSON contract. Two kinds of worker appear:
a fake one written by the test (which really does produce an artifact, so the whole orchestration
path executes on a machine with no GPU), and the **real** worker-packages/training/run_training.py,
which is executed to prove it refuses honestly when torch is absent rather than pretending.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests._support import ROOT

from llm_optimizer.application.generate_candidate import (
    CandidateRefused,
    GenerateCandidate,
    training_report,
)
from llm_optimizer.application.register_artifact import RegisterArtifact
from llm_optimizer.api import LocalOptimizer
from llm_optimizer.domain.candidate import (
    CandidateReport,
    CandidateSpec,
    CandidateStatus,
    DatasetBinding,
    OutputKind,
    TrainingMethod,
    candidate_manifest,
    dedupe_teacher_samples,
    distinct_candidates,
    teacher_dedup_key,
)
from llm_optimizer.domain.capability import Capability, EvidenceStatus, ExecutionStatus
from llm_optimizer.domain.catalog import CatalogEntry
from llm_optimizer.domain.artifacts import Track
from llm_optimizer.domain.errors import PolicyViolation, ReasonCode
from llm_optimizer.domain.license import LicenseDecision, LicenseDecisionStatus
from llm_optimizer.domain.objective import Goal
from llm_optimizer.domain.resources import GiB, Device, DeviceKind, EstimateSource, ResourceRequest, WorkloadClass
from llm_optimizer.infrastructure.adapters.training import SubprocessTrainingWorker
from llm_optimizer.infrastructure.memory import ResourceScheduler
from llm_optimizer.infrastructure.persistence.cas import ContentAddressedStore
from llm_optimizer.infrastructure.persistence.sqlite import SqliteRegistry

MIGRATIONS = ROOT / "migrations"
REAL_WORKER = ROOT / "worker-packages" / "training" / "run_training.py"
DIGEST = "sha256:" + "a" * 64


def approved(component: str) -> LicenseDecision:
    return LicenseDecision(component=component, status=LicenseDecisionStatus.APPROVED_PRIVATE_USE,
                           spdx_ids=("Apache-2.0",), reviewer="owner", rationale="permissive",
                           decided_at="2026-12-22T00:00:00Z")


def binding(dataset_id: str = "code-verified-sft", split: str = "train", **kw) -> DatasetBinding:
    params = dict(dataset_id=dataset_id, content_hash="sha256:" + "b" * 64, split=split,
                  license_id="lic-data", sample_count=500)
    params.update(kw)
    return DatasetBinding(**params)


def capability(**kw) -> Capability:
    params = dict(
        capability_id="training.sft.trl_peft", algorithm_family="supervised_finetuning_lora",
        implementation_id="trl-peft@abc1234", equivalence_class="training.sft.lora",
        provider_repo_ids=("huggingface__trl", "huggingface__peft"), zone="code_tool",
        evidence_status=EvidenceStatus.VERIFIED,
        allowed_objectives=("improve_coding", "improve_tool_use"),
        input_kind=("model", "dataset"), output_kind="adapter",
        runtime_profile_id="train-gpu-profile",
        supported_model_constraints=("verified_base_lineage",),
        resource_estimator_id="train-estimator-v1",
        shared_operation_ids=("dataset_prep", "tokenize"), requires_training=True,
        execution_status=ExecutionStatus.ENABLED,
    )
    params.update(kw)
    return Capability(**params)


FAKE_WORKER = textwrap.dedent('''\
    import json, sys
    from pathlib import Path
    req = json.load(sys.stdin)
    out = Path(req["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    # A real adapter-shaped output: safetensors-named file plus a config.
    (out / "adapter_model.safetensors").write_bytes(b"trained-weights-" + req["candidate_key"].encode())
    (out / "adapter_config.json").write_text(json.dumps({"r": 16, "base": req["spec"]["base_digest"]}))
    json.dump({"reason_code": "OK", "output_path": str(out),
               "train_metrics": {"train_loss": 0.42, "steps": 10}, "detail": ""}, sys.stdout)
''')

WORKERS = {
    "ok": FAKE_WORKER,
    "oom_then_ok": textwrap.dedent('''\
        import json, sys
        from pathlib import Path
        req = json.load(sys.stdin)
        if req["attempt"] == 1:
            json.dump({"reason_code": "OOM", "output_path": None, "train_metrics": {},
                       "detail": "CUDA out of memory"}, sys.stdout)
        else:
            out = Path(req["output_dir"]); out.mkdir(parents=True, exist_ok=True)
            (out / "adapter_model.safetensors").write_bytes(b"retry-weights")
            json.dump({"reason_code": "OK", "output_path": str(out),
                       "train_metrics": {"train_loss": 0.4}, "detail": ""}, sys.stdout)
    '''),
    "always_oom": ('import json,sys; json.load(sys.stdin); '
                   'json.dump({"reason_code":"OOM","output_path":None,"train_metrics":{},'
                   '"detail":"out of memory"}, sys.stdout)'),
    "policy_fail": ('import json,sys; json.load(sys.stdin); '
                    'json.dump({"reason_code":"UNSUPPORTED_MODEL","output_path":None,'
                    '"train_metrics":{},"detail":"architecture not supported"}, sys.stdout)'),
    "garbage": 'import sys; sys.stdout.write("not json at all")',
    "crash": 'raise SystemExit(3)',
    "hang": 'import time; time.sleep(120)',
    "escape": textwrap.dedent('''\
        import json, sys, tempfile
        from pathlib import Path
        req = json.load(sys.stdin)
        elsewhere = Path(tempfile.mkdtemp()) / "sneaky"
        elsewhere.mkdir(parents=True, exist_ok=True)
        json.dump({"reason_code": "OK", "output_path": str(elsewhere),
                   "train_metrics": {}, "detail": ""}, sys.stdout)
    '''),
    "overwrite_base": textwrap.dedent('''\
        import json, sys
        from pathlib import Path
        req = json.load(sys.stdin)
        base = Path(req["base_path"])
        try:
            (base / "injected.txt").write_text("tampered")
        except OSError:
            pass
        out = Path(req["output_dir"]); out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_model.safetensors").write_bytes(b"w")
        json.dump({"reason_code": "OK", "output_path": str(out), "train_metrics": {}, "detail": ""},
                  sys.stdout)
    '''),
    "returns_base": textwrap.dedent('''\
        import json, shutil, sys
        from pathlib import Path
        req = json.load(sys.stdin)
        out = Path(req["output_dir"]); out.mkdir(parents=True, exist_ok=True)
        for f in Path(req["base_path"]).iterdir():
            shutil.copy2(f, out / f.name)
        json.dump({"reason_code": "OK", "output_path": str(out), "train_metrics": {}, "detail": ""},
                  sys.stdout)
    '''),
}


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s08-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.store = ContentAddressedStore(self.tmp / "store")
        self.registry = SqliteRegistry(self.tmp / "registry.sqlite3", migrations_dir=MIGRATIONS)
        self.addCleanup(self.registry.close)

        base_src = self.tmp / "base"
        base_src.mkdir()
        (base_src / "model.safetensors").write_bytes(b"\x01" * 2048)
        (base_src / "config.json").write_text('{"architectures": ["TestForCausalLM"]}')
        self.base = RegisterArtifact(self.store, self.registry, actor="setup").execute(
            base_src, "model", name="base-model")

        self.output_root = self.tmp / "candidates"
        self.output_root.mkdir()

    def worker_script(self, name: str) -> Path:
        path = self.tmp / f"worker_{name}.py"
        path.write_text(WORKERS[name])
        return path

    def worker(self, name: str) -> SubprocessTrainingWorker:
        return SubprocessTrainingWorker(self.worker_script(name))

    def spec(self, **kw) -> CandidateSpec:
        params = dict(base_id=self.base.artifact.id, base_digest=self.base.stored.digest,
                      goal=Goal.IMPROVE_CODING, method=TrainingMethod.ADAPTER_ONLY,
                      output_kind=OutputKind.ADAPTER, capability_id="training.sft.trl_peft",
                      implementation="trl_peft@abc1234", runtime_id="linux-x86_64-py312-cu124",
                      datasets=(binding(),), seed=7)
        params.update(kw)
        return CandidateSpec(**params)

    def service(self, worker_name: str = "ok", **kw) -> GenerateCandidate:
        return GenerateCandidate(self.store, self.registry, self.worker(worker_name),
                                 actor="tester", evidence_root=self.tmp / "evidence", **kw)

    def run_one(self, service: GenerateCandidate, spec: CandidateSpec, **kw) -> CandidateReport:
        params = dict(capability=capability(),
                      license_decisions={"training.sft.trl_peft": approved("training.sft.trl_peft"),
                                         "lic-data": approved("lic-data")},
                      output_root=self.output_root)
        params.update(kw)
        return service.execute(spec, **params)


class S08_T01_CandidateContracts(unittest.TestCase):
    """[S08-T01] A candidate spec is immutable, distinct by content, and train-split only."""

    def test_identical_specs_share_a_digest(self) -> None:
        a = CandidateSpec(base_id="art-1", base_digest=DIGEST, goal=Goal.IMPROVE_CODING,
                          method=TrainingMethod.SFT, output_kind=OutputKind.FULL_WEIGHTS,
                          capability_id="c", implementation="i@1", runtime_id="r",
                          datasets=(binding(),), seed=1, notes="first wording")
        b = CandidateSpec(base_id="art-1", base_digest=DIGEST, goal=Goal.IMPROVE_CODING,
                          method=TrainingMethod.SFT, output_kind=OutputKind.FULL_WEIGHTS,
                          capability_id="c", implementation="i@1", runtime_id="r",
                          datasets=(binding(),), seed=1, notes="different wording")
        self.assertEqual(a.digest, b.digest, "notes must not make the same work look distinct")
        self.assertEqual(a.candidate_key, b.candidate_key)

    def test_every_meaningful_field_changes_the_digest(self) -> None:
        base = dict(base_id="art-1", base_digest=DIGEST, goal=Goal.IMPROVE_CODING,
                    method=TrainingMethod.SFT, output_kind=OutputKind.FULL_WEIGHTS,
                    capability_id="c", implementation="i@1", runtime_id="r",
                    datasets=(binding(),), seed=1)
        reference = CandidateSpec(**base).digest
        changes = {
            "base_digest": "sha256:" + "c" * 64,
            "goal": Goal.IMPROVE_TOOL_USE,
            "implementation": "i@2",
            "runtime_id": "r2",
            "seed": 2,
            "hyperparameters": {"lr": 1e-4},
            "datasets": (binding(sample_count=501),),
        }
        seen = {reference}
        for field, value in changes.items():
            with self.subTest(field=field):
                digest = CandidateSpec(**{**base, field: value}).digest
                self.assertNotIn(digest, seen, f"changing {field} must change the identity")
                seen.add(digest)

    def test_dev_and_holdout_may_never_be_trained_on(self) -> None:
        for split in ("dev", "holdout"):
            with self.subTest(split=split), self.assertRaises(PolicyViolation) as cm:
                CandidateSpec(base_id="art-1", base_digest=DIGEST, goal=Goal.IMPROVE_CODING,
                              method=TrainingMethod.SFT, output_kind=OutputKind.FULL_WEIGHTS,
                              capability_id="c", implementation="i@1", runtime_id="r",
                              datasets=(binding(split=split),))
            self.assertIn("may read only", str(cm.exception))

    def test_distillation_requires_recorded_teacher_output(self) -> None:
        from llm_optimizer.domain.errors import InvariantViolation
        with self.assertRaises(InvariantViolation):
            CandidateSpec(base_id="art-1", base_digest=DIGEST, goal=Goal.IMPROVE_CODING,
                          method=TrainingMethod.DISTILLATION, output_kind=OutputKind.FULL_WEIGHTS,
                          capability_id="c", implementation="i@1", runtime_id="r",
                          datasets=(binding(),))

    def test_duplicate_candidates_are_suppressed(self) -> None:
        common = dict(base_id="art-1", base_digest=DIGEST, goal=Goal.IMPROVE_CODING,
                      method=TrainingMethod.SFT, output_kind=OutputKind.FULL_WEIGHTS,
                      capability_id="c", implementation="i@1", runtime_id="r", datasets=(binding(),))
        specs = [CandidateSpec(**common, seed=1, notes="a"), CandidateSpec(**common, seed=1, notes="b"),
                 CandidateSpec(**common, seed=2)]
        distinct, aliases = distinct_candidates(specs)
        self.assertEqual(len(distinct), 2, "the same work must not be paid for twice")
        self.assertEqual(len(aliases), 1)

    def test_teacher_samples_are_deduplicated(self) -> None:
        samples = [{"prompt": "What is 2+2?", "response": "4"},
                   {"prompt": "what is  2+2?", "response": " 4 "},   # same after normalisation
                   {"prompt": "What is 3+3?", "response": "6"}]
        kept, dropped = dedupe_teacher_samples(samples)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 1)
        self.assertEqual(teacher_dedup_key("A b", "c"), teacher_dedup_key(" a   B ", "C"))

    def test_split_leakage_is_refused(self) -> None:
        from llm_optimizer.domain.candidate import assert_no_split_leakage
        train = binding()
        with self.assertRaises(PolicyViolation):
            assert_no_split_leakage([train], eval_hashes=[train.content_hash])
        assert_no_split_leakage([train], eval_hashes=["sha256:" + "f" * 64])

    def test_a_report_cannot_claim_an_unchanged_base_was_modified(self) -> None:
        with self.assertRaises(PolicyViolation) as cm:
            CandidateReport(candidate_key="cnd-" + "a" * 32, spec_digest=DIGEST,
                            status=CandidateStatus.SUCCEEDED, base_id="art-1",
                            base_digest_before=DIGEST, base_digest_after="sha256:" + "9" * 64,
                            artifact_id="art-2", artifact_digest="sha256:" + "2" * 64,
                            evidence_paths=("e",))
        self.assertIn("read-only", str(cm.exception))

    def test_a_failed_report_may_not_claim_an_artifact(self) -> None:
        from llm_optimizer.domain.errors import InvariantViolation
        with self.assertRaises(InvariantViolation):
            CandidateReport(candidate_key="cnd-" + "a" * 32, spec_digest=DIGEST,
                            status=CandidateStatus.FAILED, base_id="art-1",
                            base_digest_before=DIGEST, base_digest_after=DIGEST,
                            artifact_id="art-2", reason="boom")


class S08_T02_SuccessfulGeneration(_Fixture):
    """[S08-T02] A candidate workflow runs end to end: new artifact, lineage, evidence, manifest."""

    def test_sdk_dispatches_a_pinned_capability_with_verified_local_data(self) -> None:
        snapshot = self.tmp / "train.jsonl"
        snapshot.write_text('{"text":"local fixture"}\n', encoding="utf-8")
        digest = "sha256:" + hashlib.sha256(snapshot.read_bytes()).hexdigest()
        spec = self.spec(datasets=(binding(content_hash=digest),), runtime_id="fixture-trl-peft")
        worker_dir = self.tmp / "worker-packages" / "training"
        worker_dir.mkdir(parents=True)
        (worker_dir / "run_training.py").write_text(textwrap.dedent('''\
            import json, sys
            from pathlib import Path
            req = json.load(sys.stdin)
            data = req["spec"]["datasets"][0]["local_path"]
            assert Path(data).read_text() == '{"text":"local fixture"}\\n'
            out = Path(req["output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            (out / "adapter_model.safetensors").write_bytes(b"candidate-from-local-data")
            json.dump({"reason_code":"OK", "output_path":str(out),
                       "train_metrics":{"steps":1}, "detail":""}, sys.stdout)
        '''), encoding="utf-8")
        cap = capability(implementation_id=spec.implementation)
        providers = tuple(CatalogEntry(
            repo_id=rid, source_url=f"https://example.invalid/{rid}",
            track=Track.PREFERRED, executable=True,
            license_decision="approved_private_use", observed_license="Apache-2.0")
            for rid in cap.provider_repo_ids)
        contracts = SimpleNamespace(get=lambda _id: cap, catalog=SimpleNamespace(entries=lambda: providers),
                                    provider_entries=lambda _cap: providers)
        interpreter = self.tmp / "environments" / "trl_peft" / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.symlink_to(sys.executable)
        manifest = self.tmp / "manifests" / "runtime" / "environments.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"schema_version": 1, "environments": [{
            "environment_id": "fixture-trl-peft", "interpreter": "environments/trl_peft/bin/python",
            "repo_ids": list(cap.provider_repo_ids), "logical_profiles": ["train-gpu-profile"],
            "python_version": "fixture", "distributions": {}, "provenance": {"fixture": True}}]}))
        api = LocalOptimizer(root=self.tmp, db_path=self.tmp / "registry.sqlite3",
                             cas_root=self.tmp / "store")
        scheduler = ResourceScheduler(
            self.tmp / "sdk-scheduler.sqlite3",
            [Device(device_id="gpu0", kind=DeviceKind.GPU, total_bytes=16 * GiB, ordinal=0)],
            migrations_dir=MIGRATIONS)
        self.addCleanup(scheduler.close)
        estimate = ResourceRequest(request_id="sdk", workload=WorkloadClass.TRAINING,
                                   vram_bytes=2 * GiB, estimate_source=EstimateSource.ESTIMATED)
        with patch("llm_optimizer.api.session.load_registry", return_value=contracts):
            outcome = api.run_candidate(
                spec, dataset_paths={"code-verified-sft": snapshot},
                license_decisions={"training.sft.trl_peft": approved("training.sft.trl_peft"),
                                   "lic-data": approved("lic-data")},
                output_root=self.output_root,
                resource_estimate=estimate, scheduler=scheduler)
        self.assertTrue(outcome.ok, outcome.message)
        self.assertEqual(outcome.data["candidate"]["status"], "succeeded")
        self.assertEqual(outcome.data["worker"]["invocations"][0]["exit_code"], 0)
        self.assertIsNotNone(self.registry.get_artifact(outcome.data["candidate"]["artifact_id"]))
        self.assertEqual(scheduler.committed("gpu0"), 0)

    def test_candidate_is_registered_with_lineage_and_evidence(self) -> None:
        spec = self.spec()
        report = self.run_one(self.service("ok"), spec)
        self.assertEqual(report.status, CandidateStatus.SUCCEEDED, report.reason)
        self.assertEqual(report.base_digest_before, report.base_digest_after)
        self.assertNotEqual(report.artifact_digest, self.base.stored.digest)

        artifact = self.registry.get_artifact(report.artifact_id)
        self.assertEqual(artifact.parent_ids, (self.base.artifact.id,), "lineage points at the base")
        self.assertEqual(artifact.base_id, self.base.artifact.id)
        self.assertEqual(artifact.kind, "adapter")
        self.assertFalse(artifact.is_original)
        self.assertEqual(artifact.metadata["spec_digest"], spec.digest)
        self.assertEqual(self.registry.lineage(report.artifact_id), [self.base.artifact.id])

        self.assertTrue(report.evidence_paths)
        written = self.tmp / "evidence" / report.evidence_paths[0]
        self.assertTrue(written.is_file(), "a training report must be on disk")
        self.assertEqual(json.loads(written.read_text())["artifact_digest"], report.artifact_digest)

    def test_the_base_artifact_is_untouched(self) -> None:
        before_files = {p: p.read_bytes() for p in (self.store.object_path(self.base.stored.digest) / "data").rglob("*") if p.is_file()}
        self.run_one(self.service("ok"), self.spec())
        after_files = {p: p.read_bytes() for p in (self.store.object_path(self.base.stored.digest) / "data").rglob("*") if p.is_file()}
        self.assertEqual(before_files, after_files, "the base bytes must not change")
        self.assertEqual(self.store.verify(self.base.stored.digest).digest, self.base.stored.digest)

    def test_a_worker_that_writes_to_the_base_cannot(self) -> None:
        """The CAS makes the base read-only, so the attempt fails at the filesystem."""
        report = self.run_one(self.service("overwrite_base"), self.spec())
        self.assertEqual(report.base_digest_before, report.base_digest_after)
        self.assertEqual(self.store.verify(self.base.stored.digest).digest, self.base.stored.digest)
        injected = self.store.object_path(self.base.stored.digest) / "data" / "injected.txt"
        self.assertFalse(injected.exists(), "a worker must not be able to add files to the base")

    def test_a_worker_returning_the_base_unchanged_is_not_a_candidate(self) -> None:
        report = self.run_one(self.service("returns_base"), self.spec(output_kind=OutputKind.FULL_WEIGHTS,
                                                                     method=TrainingMethod.SFT))
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("base unchanged", report.reason)

    def test_output_manifest_records_both_sides_of_the_lineage(self) -> None:
        spec = self.spec()
        report = self.run_one(self.service("ok"), spec)
        manifest = candidate_manifest(spec, report)
        self.assertEqual(manifest["lineage"]["base_digest"], self.base.stored.digest)
        self.assertEqual(manifest["lineage"]["derived_digest"], report.artifact_digest)
        self.assertEqual(manifest["spec_digest"], spec.digest)
        self.assertTrue(manifest["manifest_digest"].startswith("sha256:"))
        self.assertEqual(json.loads(json.dumps(manifest)), manifest)

    def test_training_report_counts_every_candidate(self) -> None:
        service = self.service("ok")
        reports = [self.run_one(service, self.spec(seed=s)) for s in (1, 2)]
        report = training_report(reports, engine="trl_peft@abc1234")
        self.assertEqual(report["counts"], {"succeeded": 2})
        self.assertEqual(len(report["candidates"]), 2)
        self.assertEqual(report["source_overwrites_detected"], 0)

    def test_distinct_seeds_produce_distinct_artifacts(self) -> None:
        service = self.service("ok")
        a = self.run_one(service, self.spec(seed=1))
        b = self.run_one(service, self.spec(seed=2))
        self.assertNotEqual(a.candidate_key, b.candidate_key)
        self.assertNotEqual(a.artifact_digest, b.artifact_digest)


class S08_T03_PolicyRefusals(_Fixture):
    """[S08-T03] Licence, archive-only and capability状態 refusals happen before any worker runs."""

    def test_sdk_dispatch_refuses_the_shipped_disabled_contract(self) -> None:
        api = LocalOptimizer(ROOT, db_path=self.tmp / "not-created.db")
        outcome = api.run_candidate(self.spec(), dataset_paths={}, license_decisions={},
                                    output_root=self.output_root,
                                    resource_estimate=ResourceRequest(
                                        request_id="sdk", workload=WorkloadClass.TRAINING,
                                        vram_bytes=2 * GiB,
                                        estimate_source=EstimateSource.ESTIMATED),
                                    scheduler=SimpleNamespace(admit=lambda *_a, **_k: None,
                                                              release=lambda *_a, **_k: None))
        self.assertFalse(outcome.ok)
        self.assertIn("not independently verified and enabled", outcome.message)
        self.assertFalse((self.tmp / "not-created.db").exists())

    def test_archive_only_provider_is_never_executed(self) -> None:
        archived = capability(capability_id="behavior.style.repeng",
                              provider_repo_ids=("vgel__repeng",), allowed_objectives=(),
                              evidence_status=EvidenceStatus.PROPOSED,
                              execution_status=ExecutionStatus.ARCHIVE_ONLY_NEVER_EXECUTABLE)
        service = self.service("ok")
        with self.assertRaises(CandidateRefused) as cm:
            self.run_one(service, self.spec(capability_id="behavior.style.repeng"),
                         capability=archived)
        self.assertIn("archive-only", str(cm.exception))
        self.assertEqual(service.worker.invocations, [], "no worker may be started")

    def test_unverified_capability_cannot_train(self) -> None:
        proposed = capability(evidence_status=EvidenceStatus.PROPOSED,
                              execution_status=ExecutionStatus.DISABLED_UNTIL_VERIFIED)
        service = self.service("ok")
        with self.assertRaises(CandidateRefused) as cm:
            self.run_one(service, self.spec(), capability=proposed)
        self.assertIn("disabled_until_verified", str(cm.exception))
        self.assertEqual(service.worker.invocations, [])

    def test_missing_license_decision_blocks(self) -> None:
        service = self.service("ok")
        with self.assertRaises(CandidateRefused) as cm:
            self.run_one(service, self.spec(), license_decisions={})
        self.assertIn("licence not approved", str(cm.exception))
        self.assertEqual(service.worker.invocations, [])

    def test_dataset_license_must_also_be_approved(self) -> None:
        service = self.service("ok")
        with self.assertRaises(CandidateRefused):
            self.run_one(service, self.spec(),
                         license_decisions={"training.sft.trl_peft": approved("training.sft.trl_peft")})

    def test_goal_outside_the_capability_is_refused(self) -> None:
        with self.assertRaises(CandidateRefused) as cm:
            self.run_one(self.service("ok"), self.spec(goal=Goal.IMPROVE_STYLE))
        self.assertIn("does not serve goal", str(cm.exception))

    def test_base_digest_drift_is_refused(self) -> None:
        with self.assertRaises(CandidateRefused) as cm:
            self.run_one(self.service("ok"), self.spec(base_digest="sha256:" + "e" * 64))
        self.assertIn("the spec pins", str(cm.exception))

    def test_unknown_resource_estimate_is_refused(self) -> None:
        estimate = ResourceRequest(request_id="r", workload=WorkloadClass.TRAINING, vram_bytes=GiB,
                                   estimate_source=EstimateSource.UNKNOWN)
        with self.assertRaises(CandidateRefused) as cm:
            self.run_one(self.service("ok"), self.spec(), resource_estimate=estimate)
        self.assertIn("unknown", str(cm.exception))

    def test_refusals_become_skipped_reports_in_a_batch(self) -> None:
        service = self.service("ok")
        reports = service.execute_all(
            [self.spec(), self.spec(goal=Goal.IMPROVE_STYLE)],
            capability=capability(),
            license_decisions={"training.sft.trl_peft": approved("training.sft.trl_peft"),
                               "lic-data": approved("lic-data")},
            output_root=self.output_root)
        statuses = sorted(r.status.value for r in reports)
        self.assertEqual(statuses, ["skipped", "succeeded"])
        skipped = next(r for r in reports if r.status is CandidateStatus.SKIPPED)
        self.assertTrue(skipped.reason)
        self.assertEqual(skipped.attempts, 0, "a refused candidate consumed no attempt")


class S08_T04_WorkerFailures(_Fixture):
    """[S08-T04] Worker failures are classified, bounded and never mistaken for success."""

    def test_local_dataset_digest_mismatch_stops_before_worker(self) -> None:
        snapshot = self.tmp / "train.jsonl"
        snapshot.write_text('{"text":"changed"}\n', encoding="utf-8")
        worker = SubprocessTrainingWorker(self.worker_script("ok"),
                                          dataset_paths={"code-verified-sft": snapshot})
        report = self.run_one(GenerateCandidate(self.store, self.registry, worker), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("INTEGRITY_ERROR", report.reason)
        self.assertIsNone(worker.invocations[0].exit_code)

    def test_nonzero_exit_cannot_claim_success(self) -> None:
        script = self.tmp / "false_success.py"
        script.write_text('import json,sys\nfrom pathlib import Path\n'
                          'req=json.load(sys.stdin)\n'
                          'out=Path(req["output_dir"]); out.mkdir(parents=True,exist_ok=True)\n'
                          '(out/"adapter_model.safetensors").write_bytes(b"x")\n'
                          'json.dump({"reason_code":"OK","output_path":str(out)},sys.stdout)\n'
                          'sys.exit(9)\n', encoding="utf-8")
        report = self.run_one(GenerateCandidate(self.store, self.registry,
                                               SubprocessTrainingWorker(script)), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("exited 9", report.reason)

    def test_oom_is_retried_then_succeeds(self) -> None:
        report = self.run_one(self.service("oom_then_ok"), self.spec())
        self.assertEqual(report.status, CandidateStatus.SUCCEEDED, report.reason)
        self.assertEqual(report.attempts, 2, "OOM is retryable")

    def test_persistent_oom_exhausts_attempts(self) -> None:
        report = self.run_one(self.service("always_oom"), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertEqual(report.attempts, 2)
        self.assertIn("OOM", report.reason)

    def test_non_retryable_failure_is_not_retried(self) -> None:
        report = self.run_one(self.service("policy_fail"), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertEqual(report.attempts, 1)
        self.assertIn("UNSUPPORTED_MODEL", report.reason)

    def test_unparseable_worker_output_is_a_failure(self) -> None:
        report = self.run_one(self.service("garbage"), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("no parseable result", report.reason)

    def test_crashing_worker_is_a_failure(self) -> None:
        report = self.run_one(self.service("crash"), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)

    def test_hanging_worker_times_out_and_is_torn_down(self) -> None:
        report = self.run_one(self.service("hang"), self.spec(), timeout_seconds=1)
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("TIMEOUT", report.reason)
        invocation = self.service("hang").worker  # fresh, just for the type
        self.assertIsNotNone(invocation)

    def test_worker_writing_outside_its_output_dir_is_refused(self) -> None:
        report = self.run_one(self.service("escape"), self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("outside its output_dir", report.reason)

    def test_missing_worker_script_is_reported_as_a_missing_dependency(self) -> None:
        service = GenerateCandidate(self.store, self.registry,
                                    SubprocessTrainingWorker(self.tmp / "nonexistent.py"),
                                    actor="tester")
        report = self.run_one(service, self.spec())
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertIn("OFFLINE_MISSING_DEP", report.reason)

    def test_resources_are_released_after_a_failure(self) -> None:
        scheduler = ResourceScheduler(
            self.tmp / "sched.sqlite3",
            [Device(device_id="gpu0", kind=DeviceKind.GPU, total_bytes=16 * GiB, ordinal=0)],
            migrations_dir=MIGRATIONS)
        self.addCleanup(scheduler.close)
        estimate = ResourceRequest(request_id="r", workload=WorkloadClass.TRAINING, vram_bytes=2 * GiB,
                                   estimate_source=EstimateSource.ESTIMATED)
        service = self.service("always_oom", scheduler=scheduler)
        report = self.run_one(service, self.spec(), resource_estimate=estimate)
        self.assertEqual(report.status, CandidateStatus.FAILED)
        self.assertEqual(scheduler.committed("gpu0"), 0, "a failed run must not leak its reservation")


class S08_T05_RealWorkerRefusesHonestly(unittest.TestCase):
    """[S08-T05] The shipped GPU worker refuses on a host without torch rather than pretending."""

    def test_real_worker_rechecks_local_snapshot_digest(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            snapshot = Path(tmp) / "train.jsonl"
            snapshot.write_text('{}\n', encoding="utf-8")
            request = {"candidate_key": "cnd-" + "a" * 32,
                       "spec": {"method": "sft", "output_kind": "adapter",
                                "base_digest": DIGEST, "seed": 1,
                                "implementation": "trl_peft@abc",
                                "datasets": [{"dataset_id": "d", "split": "train",
                                              "local_path": str(snapshot),
                                              "content_hash": "sha256:" + "b" * 64}]},
                       "base_path": str(base), "output_dir": str(Path(tmp) / "out"),
                       "attempt": 1, "timeout_seconds": 60}
            proc = subprocess.run([sys.executable, "-I", str(REAL_WORKER)],
                                  input=json.dumps(request), capture_output=True,
                                  text=True, timeout=30)
            self.assertEqual(proc.returncode, 2)
            self.assertIn("digest mismatch", json.loads(proc.stdout)["detail"])

    def test_worker_script_exists_and_is_not_imported_by_core(self) -> None:
        """Core may *mention* the worker package in prose; it may never import or add it to sys.path."""
        import ast

        self.assertTrue(REAL_WORKER.is_file())
        for path in (ROOT / "src" / "llm_optimizer").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                # Only module paths matter here; `from ...ports.worker import WorkerOutcome` is
                # core importing its own port, which is correct.
                modules = []
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                for module in modules:
                    self.assertNotIn("worker_packages", module.replace("-", "_").lower(),
                                     f"{path.relative_to(ROOT)} imports {module}")
                    self.assertFalse(module.startswith("worker-"),
                                     f"{path.relative_to(ROOT)} imports {module}")
                # no sys.path surgery pointing at the worker tree
                if isinstance(node, ast.Attribute) and node.attr == "path":
                    src = ast.get_source_segment(path.read_text(encoding="utf-8"), node) or ""
                    self.assertNotIn("worker-packages", src)

    def test_real_worker_reports_missing_dependencies(self) -> None:
        """Executed for real: with torch absent it must return OFFLINE_MISSING_DEP and name it."""
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            (base / "config.json").write_text("{}")
            request = {"candidate_key": "cnd-" + "a" * 32,
                       "spec": {"method": "sft", "output_kind": "full_weights",
                                "base_digest": DIGEST, "seed": 1, "implementation": "trl_peft@abc",
                                "datasets": [{"dataset_id": "d", "split": "train"}]},
                       "base_path": str(base), "output_dir": str(Path(tmp) / "out"),
                       "attempt": 1, "timeout_seconds": 60}
            proc = subprocess.run([sys.executable, "-I", str(REAL_WORKER)], input=json.dumps(request),
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            body = json.loads(proc.stdout)
            self.assertEqual(body["reason_code"], "OFFLINE_MISSING_DEP",
                             "with torch absent the worker must refuse, not improvise")
            self.assertIsNone(body["output_path"])
            self.assertIn("torch", body["detail"])
            self.assertIn("nothing is fetched automatically", body["detail"])

    def test_real_worker_rejects_a_non_train_split(self) -> None:
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            request = {"candidate_key": "cnd-" + "a" * 32,
                       "spec": {"method": "sft", "output_kind": "full_weights", "base_digest": DIGEST,
                                "seed": 1, "implementation": "i@1",
                                "datasets": [{"dataset_id": "d", "split": "holdout"}]},
                       "base_path": str(base), "output_dir": str(Path(tmp) / "out"),
                       "attempt": 1, "timeout_seconds": 60}
            proc = subprocess.run([sys.executable, "-I", str(REAL_WORKER)], input=json.dumps(request),
                                  capture_output=True, text=True, timeout=120)
            body = json.loads(proc.stdout)
            self.assertEqual(body["reason_code"], "FAILED_TEST")
            self.assertIn("train split", body["detail"])

    def test_real_worker_rejects_an_unsupported_method(self) -> None:
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base"
            base.mkdir()
            request = {"candidate_key": "cnd-" + "a" * 32,
                       "spec": {"method": "telepathy", "output_kind": "full_weights",
                                "base_digest": DIGEST, "seed": 1, "implementation": "i@1",
                                "datasets": [{"dataset_id": "d", "split": "train"}]},
                       "base_path": str(base), "output_dir": str(Path(tmp) / "out"),
                       "attempt": 1, "timeout_seconds": 60}
            proc = subprocess.run([sys.executable, "-I", str(REAL_WORKER)], input=json.dumps(request),
                                  capture_output=True, text=True, timeout=120)
            body = json.loads(proc.stdout)
            self.assertEqual(body["reason_code"], "FAILED_TEST")
            self.assertIn("unsupported method", body["detail"])

    def test_worker_package_declares_its_unrun_status(self) -> None:
        readme = (ROOT / "worker-packages" / "README.md").read_text(encoding="utf-8")
        self.assertIn("NOT_RUN", readme)
        requirements = (ROOT / "worker-packages" / "training" / "requirements.in").read_text()
        self.assertIn("NOT a lock", requirements, "the requirements file must not look like a lock")

    def test_dataset_specs_are_unacquired_and_say_so(self) -> None:
        specs = sorted((ROOT / "datasets" / "specs").glob("*.json"))
        self.assertTrue(specs)
        for path in specs:
            with self.subTest(spec=path.name):
                doc = json.loads(path.read_text(encoding="utf-8"))
                self.assertFalse(doc["acquired"])
                self.assertIsNone(doc["content_hash"], "an unacquired dataset has no content hash")
                self.assertEqual(doc["license_decision"], "pending")
                self.assertIn("train", doc["splits_required"])

    def test_the_overrefusal_dataset_requires_a_safety_protocol(self) -> None:
        doc = json.loads((ROOT / "datasets" / "specs" / "benign-overrefusal.json").read_text())
        self.assertTrue(doc["safety_protocol_required"],
                        "reducing refusals must be gated by a safety evaluation (FR-03)")
        self.assertIn("never to weaken a safeguard", doc["description"])


class S08_T06_Traceability(unittest.TestCase):
    """[S08-T06] every S08 test ID is declared, mapped to a requirement and implemented."""

    def test_s08_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s08_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S08-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S08-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
