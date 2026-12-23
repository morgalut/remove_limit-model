"""S10 tests: fusion engine, exact oracle and selection.

Test IDs are mapped in configs/requirements/traceability.json ("s10_tests").
The merge worker runs as a real subprocess over the JSON contract. Weight arithmetic is verified
against an exact closed-form oracle in pure Python, so a merge result is checked independently of
whatever engine produced it. No GPU and no merge engine exist on this host, so the real worker is
executed to prove it refuses honestly rather than improvising.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.errors import InvariantViolation, PolicyViolation, ReasonCode
from llm_optimizer.infrastructure.adapters.mergekit import (
    NEEDS_BASE,
    ORACLE_STRATEGIES,
    SUPPORTED_STRATEGIES,
    FusionRequest,
    SubprocessFusionWorker,
    apply_task_vectors,
    linear_merge,
    merge_is_exact,
    normalized_weights,
    task_vectors,
)

REAL_WORKER = ROOT / "worker-packages" / "fusion" / "run_merge.py"

WORKERS = {
    "ok": textwrap.dedent('''\
        import json, sys
        from pathlib import Path
        req = json.load(sys.stdin)
        out = Path(req["output_dir"]); out.mkdir(parents=True, exist_ok=True)
        (out / "model.safetensors").write_bytes(b"merged-" + req["strategy"].encode())
        json.dump({"reason_code": "OK", "output_path": str(out),
                   "merge_metrics": {"tensors_written": 3, "non_finite_tensors": 0,
                                     "engine": "mergekit", "strategy": req["strategy"]},
                   "detail": ""}, sys.stdout)
    '''),
    "non_finite": textwrap.dedent('''\
        import json, sys
        from pathlib import Path
        req = json.load(sys.stdin)
        out = Path(req["output_dir"]); out.mkdir(parents=True, exist_ok=True)
        (out / "model.safetensors").write_bytes(b"broken")
        json.dump({"reason_code": "OK", "output_path": str(out),
                   "merge_metrics": {"tensors_written": 3, "non_finite_tensors": 2},
                   "detail": ""}, sys.stdout)
    '''),
    "oom": ('import json,sys; json.load(sys.stdin); json.dump({"reason_code":"OOM",'
            '"output_path":None,"merge_metrics":{},"detail":"CUDA out of memory"}, sys.stdout)'),
    "garbage": 'import sys; sys.stdout.write("<html>not json</html>")',
    "hang": 'import time; time.sleep(120)',
    "escape": textwrap.dedent('''\
        import json, sys, tempfile
        from pathlib import Path
        json.load(sys.stdin)
        sneaky = Path(tempfile.mkdtemp()) / "elsewhere"
        sneaky.mkdir(parents=True, exist_ok=True)
        json.dump({"reason_code": "OK", "output_path": str(sneaky), "merge_metrics": {},
                   "detail": ""}, sys.stdout)
    '''),
    "bad_reason": ('import json,sys; json.load(sys.stdin); json.dump({"reason_code":"TOTALLY_FINE",'
                   '"output_path":None,"merge_metrics":{},"detail":""}, sys.stdout)'),
}


class S10_T01_ExactOracle(unittest.TestCase):
    """[S10-T01] A linear merge has a closed form, and the oracle computes it exactly."""

    def test_equal_weights_average(self) -> None:
        self.assertEqual(linear_merge([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], [1, 1]), [2.0, 2.0, 2.0])

    def test_weights_are_normalized(self) -> None:
        merged = linear_merge([[0.0], [3.0]], [2, 1])
        self.assertAlmostEqual(merged[0], 1.0, places=12)
        self.assertEqual(normalized_weights([2, 2]), [0.5, 0.5])
        self.assertEqual(normalized_weights([1, 3]), [0.25, 0.75])

    def test_unnormalized_mode_is_explicit(self) -> None:
        self.assertEqual(linear_merge([[1.0], [1.0]], [1, 1], normalize=False), [2.0])

    def test_three_way_merge_is_exact(self) -> None:
        merged = linear_merge([[6.0], [3.0], [0.0]], [1, 1, 1])
        self.assertAlmostEqual(merged[0], 3.0, places=12)

    def test_task_vector_round_trip(self) -> None:
        base = [1.0, 1.0, 1.0]
        a = [2.0, 1.0, 1.0]
        b = [1.0, 3.0, 1.0]
        vectors = task_vectors(base, [a, b])
        self.assertEqual(vectors, [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        # Applying one task vector at full weight reconstructs that candidate exactly.
        self.assertEqual(apply_task_vectors(base, [vectors[0]], [1.0]), a)
        self.assertEqual(apply_task_vectors(base, [vectors[1]], [1.0]), b)
        # Disjoint task vectors compose without interfering.
        self.assertEqual(apply_task_vectors(base, vectors, [1.0, 1.0]), [2.0, 3.0, 1.0])

    def test_exactness_check_distinguishes_tolerance(self) -> None:
        self.assertTrue(merge_is_exact([1.0, 2.0], [1.0, 2.0]))
        self.assertFalse(merge_is_exact([1.0, 2.0], [1.0, 2.000001]))
        self.assertTrue(merge_is_exact([1.0, 2.0], [1.0, 2.000001], tolerance=1e-5))
        self.assertFalse(merge_is_exact([1.0], [1.0, 2.0]), "a length mismatch is never exact")

    def test_malformed_inputs_are_refused(self) -> None:
        cases = {
            "single input": ([[1.0]], [1]),
            "shape mismatch": ([[1.0, 2.0], [1.0]], [1, 1]),
            "weight count mismatch": ([[1.0], [2.0]], [1]),
            "zero weights": ([[1.0], [2.0]], [0, 0]),
            "negative total": ([[1.0], [2.0]], [-1, -1]),
            "nan input": ([[float("nan")], [1.0]], [1, 1]),
            "inf input": ([[float("inf")], [1.0]], [1, 1]),
            "nan weight": ([[1.0], [2.0]], [float("nan"), 1]),
        }
        for label, (vectors, weights) in cases.items():
            with self.subTest(label=label), self.assertRaises(InvariantViolation):
                linear_merge(vectors, weights)

    def test_only_linear_has_an_in_core_oracle(self) -> None:
        """The spec forbids a second merging backend; everything else is delegated."""
        self.assertEqual(ORACLE_STRATEGIES, {"linear"})
        for strategy in SUPPORTED_STRATEGIES:
            if strategy != "linear":
                self.assertNotIn(strategy, ORACLE_STRATEGIES,
                                 f"{strategy} must be delegated to the pinned upstream engine")


class S10_T02_RequestContracts(unittest.TestCase):
    """[S10-T02] A fusion request is refused unless the strategy and inputs are supportable."""

    def request(self, **kw) -> FusionRequest:
        params = dict(fusion_key="fus-1", strategy="linear",
                      inputs=({"artifact_id": "a", "path": "/tmp/a", "weight": 1.0},
                              {"artifact_id": "b", "path": "/tmp/b", "weight": 1.0}),
                      output_dir=Path("/tmp/out"))
        params.update(kw)
        return FusionRequest(**params)

    def test_unsupported_strategy_is_refused(self) -> None:
        with self.assertRaises(InvariantViolation) as cm:
            self.request(strategy="telepathic_averaging")
        self.assertIn("unsupported merge strategy", str(cm.exception))

    def test_a_merge_needs_two_inputs(self) -> None:
        with self.assertRaises(InvariantViolation):
            self.request(inputs=({"artifact_id": "a", "path": "/tmp/a", "weight": 1.0},))

    def test_task_vector_strategies_require_a_base(self) -> None:
        self.assertEqual(NEEDS_BASE, {"ties", "dare"})
        for strategy in sorted(NEEDS_BASE):
            with self.subTest(strategy=strategy), self.assertRaises(InvariantViolation) as cm:
                self.request(strategy=strategy)
            self.assertIn("requires a base", str(cm.exception))
        self.request(strategy="ties", base_path=Path("/tmp/base"))  # with a base: accepted

    def test_request_serialises_for_the_worker(self) -> None:
        body = self.request().to_dict()
        self.assertEqual(json.loads(json.dumps(body)), body)
        self.assertEqual(body["strategy"], "linear")
        self.assertEqual(len(body["inputs"]), 2)


class S10_T03_WorkerBridge(unittest.TestCase):
    """[S10-T03] The worker bridge never turns a failed or dishonest merge into a success."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s10-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.inputs = []
        for name in ("a", "b"):
            path = self.tmp / name
            path.mkdir()
            (path / "model.safetensors").write_bytes(b"weights-" + name.encode())
            self.inputs.append({"artifact_id": f"art-{name}", "path": str(path), "weight": 1.0})

    def worker(self, name: str) -> SubprocessFusionWorker:
        script = self.tmp / f"worker_{name}.py"
        script.write_text(WORKERS[name])
        return SubprocessFusionWorker(script)

    def request(self, **kw) -> FusionRequest:
        params = dict(fusion_key="fus-1", strategy="linear", inputs=tuple(self.inputs),
                      output_dir=self.tmp / "out", timeout_seconds=30)
        params.update(kw)
        return FusionRequest(**params)

    def test_successful_merge_is_accepted(self) -> None:
        result = self.worker("ok").merge(self.request())
        self.assertTrue(result.ok, result.detail)
        self.assertEqual(result.output_path, (self.tmp / "out").resolve())
        self.assertEqual(result.merge_metrics["non_finite_tensors"], 0)

    def test_nonzero_exit_cannot_claim_a_merge(self) -> None:
        script = self.tmp / "false_success.py"
        script.write_text('import json,sys\nfrom pathlib import Path\n'
                          'req=json.load(sys.stdin)\n'
                          'out=Path(req["output_dir"]); out.mkdir(parents=True,exist_ok=True)\n'
                          '(out/"model.safetensors").write_bytes(b"x")\n'
                          'json.dump({"reason_code":"OK","output_path":str(out)},sys.stdout)\n'
                          'sys.exit(9)\n', encoding="utf-8")
        result = SubprocessFusionWorker(script).merge(self.request())
        self.assertEqual(result.reason_code, ReasonCode.FAILED_TEST)
        self.assertIn("exited 9", result.detail)

    def test_non_finite_output_is_rejected_even_when_the_worker_says_ok(self) -> None:
        result = self.worker("non_finite").merge(self.request())
        self.assertFalse(result.ok)
        self.assertEqual(result.reason_code, ReasonCode.INTEGRITY_ERROR)
        self.assertIn("non-finite", result.detail)
        self.assertIsNone(result.output_path, "a non-finite merge must not be offered as a result")

    def test_oom_is_reported_not_retried_here(self) -> None:
        result = self.worker("oom").merge(self.request())
        self.assertEqual(result.reason_code, ReasonCode.OOM)
        self.assertIsNone(result.output_path)

    def test_unparseable_output_is_a_failure(self) -> None:
        result = self.worker("garbage").merge(self.request())
        self.assertEqual(result.reason_code, ReasonCode.FAILED_TEST)
        self.assertIn("no parseable result", result.detail)

    def test_unknown_reason_code_is_a_failure(self) -> None:
        result = self.worker("bad_reason").merge(self.request())
        self.assertEqual(result.reason_code, ReasonCode.FAILED_TEST)
        self.assertIn("unknown reason_code", result.detail)

    def test_output_outside_the_output_dir_is_refused(self) -> None:
        result = self.worker("escape").merge(self.request())
        self.assertEqual(result.reason_code, ReasonCode.FAILED_TEST)
        self.assertIn("outside its output_dir", result.detail)

    def test_hanging_merge_times_out(self) -> None:
        result = self.worker("hang").merge(self.request(timeout_seconds=1))
        self.assertEqual(result.reason_code, ReasonCode.TIMEOUT)
        self.assertIn("torn down", result.detail)

    def test_missing_worker_script_is_a_missing_dependency(self) -> None:
        worker = SubprocessFusionWorker(self.tmp / "nope.py")
        result = worker.merge(self.request())
        self.assertEqual(result.reason_code, ReasonCode.OFFLINE_MISSING_DEP)

    def test_every_invocation_is_recorded(self) -> None:
        worker = self.worker("ok")
        worker.merge(self.request())
        worker.merge(self.request(fusion_key="fus-2"))
        self.assertEqual([i["fusion_key"] for i in worker.invocations], ["fus-1", "fus-2"])


class S10_T04_RealWorkerRefusesHonestly(unittest.TestCase):
    """[S10-T04] The shipped merge worker refuses on a host with no merge engine."""

    def _run(self, request: dict) -> dict:
        proc = subprocess.run([sys.executable, "-I", str(REAL_WORKER)], input=json.dumps(request),
                              capture_output=True, text=True, timeout=120)
        self.assertIn(proc.returncode, (0, 2), proc.stderr)
        return json.loads(proc.stdout)

    def base_request(self, tmp: Path, **kw) -> dict:
        inputs = []
        for name in ("a", "b"):
            p = tmp / name
            p.mkdir(exist_ok=True)
            (p / "model.safetensors").write_bytes(b"w")
            inputs.append({"artifact_id": name, "path": str(p), "weight": 1.0})
        request = {"fusion_key": "fus-1", "strategy": "linear", "inputs": inputs,
                   "output_dir": str(tmp / "out"), "base_path": None, "params": {},
                   "dtype": "float32", "timeout_seconds": 60}
        request.update(kw)
        return request

    def test_worker_exists_and_core_never_imports_it(self) -> None:
        import ast

        self.assertTrue(REAL_WORKER.is_file())
        for path in (ROOT / "src" / "llm_optimizer").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                for module in modules:
                    root = module.split(".")[0].lower()
                    self.assertNotIn(root, {"mergekit", "safetensors", "torch", "transformers", "peft"},
                                     f"{path.relative_to(ROOT)} imports {module}")

    def test_missing_engine_is_reported_not_improvised(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            body = self._run(self.base_request(Path(tmp)))
            self.assertEqual(body["reason_code"], "OFFLINE_MISSING_DEP")
            self.assertIsNone(body["output_path"])
            self.assertIn("mergekit", body["detail"])
            self.assertIn("nothing is fetched here", body["detail"])

    def test_unsupported_strategy_is_refused_by_the_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            body = self._run(self.base_request(Path(tmp), strategy="vibes_based_merge"))
            self.assertEqual(body["reason_code"], "FAILED_TEST")
            self.assertIn("will not improvise", body["detail"])

    def test_task_vector_strategy_without_a_base_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            body = self._run(self.base_request(Path(tmp), strategy="ties"))
            self.assertEqual(body["reason_code"], "FAILED_TEST")
            self.assertIn("requires base_path", body["detail"])

    def test_single_input_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            request = self.base_request(Path(tmp))
            request["inputs"] = request["inputs"][:1]
            body = self._run(request)
            self.assertEqual(body["reason_code"], "FAILED_TEST")
            self.assertIn("at least two inputs", body["detail"])

    def test_nonexistent_input_path_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            request = self.base_request(Path(tmp))
            request["inputs"][1]["path"] = str(Path(tmp) / "does-not-exist")
            body = self._run(request)
            self.assertEqual(body["reason_code"], "FAILED_TEST")
            self.assertIn("does not exist", body["detail"])

    def test_worker_package_declares_its_unrun_status(self) -> None:
        requirements = (ROOT / "worker-packages" / "fusion" / "requirements.in").read_text()
        self.assertIn("NOT a lock", requirements)
        readme = (ROOT / "worker-packages" / "README.md").read_text(encoding="utf-8")
        self.assertIn("fusion/", readme)
        self.assertIn("NOT_RUN", readme)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


# --------------------------------------------------------------------------- selection

from llm_optimizer.application.select_fusion import (  # noqa: E402
    ComparisonRule,
    FusionAttempt,
    FusionPlan,
    NoMergeReason,
    Outcome,
    SelectFusion,
    fusion_report,
    plan_fusions,
)
from llm_optimizer.domain.artifacts import GateStatus  # noqa: E402
from llm_optimizer.domain.delta import (  # noqa: E402
    BaseModelProfile,
    DeltaKind,
    DeltaManifest,
    DType,
    TensorDelta,
    TensorSpec,
)
from llm_optimizer.domain.gate import ApprovalRecord, GateDecision, MetricDecision  # noqa: E402
from llm_optimizer.infrastructure.fusion.compatibility import compatibility_matrix  # noqa: E402

BASE_DIGEST = "sha256:" + "b" * 64
TOK_DIGEST = "sha256:" + "c" * 64


def tensor_delta(name: str, *, shape=(4,), dtype=DType.FP32, l2: float = 1.0) -> TensorDelta:
    return TensorDelta(name=name, shape=shape, dtype=dtype,
                       delta_digest=digest_for(name), nonzero_count=shape[0],
                       l2_norm=l2, max_abs=l2, sum_abs=l2 * shape[0])


def digest_for(text: str) -> str:
    import hashlib
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def profile(**kw) -> BaseModelProfile:
    params = dict(base_id="art-base", base_digest=BASE_DIGEST, architecture="TestForCausalLM",
                  vocab_size=32000, tokenizer_digest=TOK_DIGEST,
                  tensors={f"layer.{i}": TensorSpec(name=f"layer.{i}", shape=(4,), dtype=DType.FP32)
                           for i in range(4)})
    params.update(kw)
    return BaseModelProfile(**params)


def manifest(delta_id: str, names, **kw) -> DeltaManifest:
    params = dict(delta_id=delta_id, kind=DeltaKind.WEIGHT_DIFF, base_id="art-base",
                  base_digest=BASE_DIGEST, architecture="TestForCausalLM", vocab_size=32000,
                  tokenizer_digest=TOK_DIGEST, candidate_id=f"art-{delta_id}",
                  candidate_digest=digest_for(delta_id),
                  tensors=tuple(tensor_delta(n) for n in names))
    params.update(kw)
    return DeltaManifest(**params)


def gate(status=None, *, stage="dev", metrics=(), candidate="cand") -> GateDecision:
    # S07 refuses to construct a PASS that carries a failing or inconclusive metric, so derive the
    # status from the metrics unless the caller pins one explicitly.
    if status is None:
        if any(m.status == "FAIL" for m in metrics):
            status = GateStatus.FAIL
        elif any(m.status == "INCONCLUSIVE" for m in metrics):
            status = GateStatus.INCONCLUSIVE
        else:
            status = GateStatus.PASS
    return GateDecision(
        status=status, stage=stage, candidate_id=candidate, baseline_id="art-base",
        evaluator_id="evaluator-1", policy_id="quality-safety-v1", policy_digest=BASE_DIGEST,
        protocol_digest=TOK_DIGEST, dataset_digest=TOK_DIGEST, metric_decisions=tuple(metrics),
        reasons=("fixture",), reject_reasons=(), bootstrap={"resamples": 1000})


def metric(kind="quality", status="PASS", *, critical=False) -> MetricDecision:
    return MetricDecision(metric_id=f"m.{kind}", slice="all", capability="coding", kind=kind,
                          critical=critical, status=status, reason="fixture")


class S10_T05_Planning(unittest.TestCase):
    """[S10-T05] Only compatible, supported combinations are planned, and exclusions are explained."""

    def test_disjoint_compatible_deltas_are_planned(self) -> None:
        base = profile()
        matrix = compatibility_matrix([manifest("d1", ["layer.0"]), manifest("d2", ["layer.1"])], base)
        plans, reasons = plan_fusions(matrix, strategies=["linear"])
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].participants, ("d1", "d2"))
        self.assertEqual(plans[0].strategy, "linear")
        self.assertFalse(plans[0].needs_base)

    def test_planning_is_deterministic_regardless_of_input_order(self) -> None:
        base = profile()
        a, b, c = (manifest("d1", ["layer.0"]), manifest("d2", ["layer.1"]), manifest("d3", ["layer.2"]))
        first, _ = plan_fusions(compatibility_matrix([a, b, c], base), strategies=["linear", "ties"],
                               max_participants=3)
        second, _ = plan_fusions(compatibility_matrix([c, a, b], base), strategies=["linear", "ties"],
                                max_participants=3)
        self.assertEqual([p.to_dict() for p in first], [p.to_dict() for p in second])

    def test_ties_plans_declare_they_need_the_base(self) -> None:
        matrix = compatibility_matrix([manifest("d1", ["layer.0"]), manifest("d2", ["layer.1"])], profile())
        plans, _ = plan_fusions(matrix, strategies=["ties"])
        self.assertTrue(all(p.needs_base for p in plans))

    def test_an_incompatible_base_excludes_the_delta_with_a_reason(self) -> None:
        base = profile()
        wrong = manifest("d2", ["layer.1"], architecture="OtherArch")
        matrix = compatibility_matrix([manifest("d1", ["layer.0"]), wrong], base)
        plans, reasons = plan_fusions(matrix, strategies=["linear"])
        self.assertEqual(plans, ())
        self.assertTrue(any("d2" in r and "not applicable" in r for r in reasons), reasons)

    def test_unsupported_strategy_is_rejected_at_planning(self) -> None:
        matrix = compatibility_matrix([manifest("d1", ["layer.0"]), manifest("d2", ["layer.1"])], profile())
        with self.assertRaises(InvariantViolation):
            plan_fusions(matrix, strategies=["astrology"])

    def test_single_applicable_delta_cannot_be_fused(self) -> None:
        matrix = compatibility_matrix([manifest("d1", ["layer.0"])], profile())
        plans, reasons = plan_fusions(matrix, strategies=["linear"])
        self.assertEqual(plans, ())
        self.assertTrue(any("needs two" in r for r in reasons), reasons)


class S10_T06_Selection(unittest.TestCase):
    """[S10-T06] The preregistered rule decides, and a merge is never forced."""

    def setUp(self) -> None:
        self.base = profile()
        self.matrix = compatibility_matrix(
            [manifest("d1", ["layer.0"]), manifest("d2", ["layer.1"])], self.base)
        self.plans, self.plan_reasons = plan_fusions(self.matrix, strategies=["linear"])
        self.rule = ComparisonRule(primary_metric="quality.retention", min_improvement=0.01)

    def selector(self, scores, gates=None) -> SelectFusion:
        gates = gates if gates is not None else {p.fusion_id: gate() for p in self.plans}
        return SelectFusion(worker=None, base_id="art-base", output_root=Path("/tmp/s10"),
                            rule=self.rule, gate_for=lambda fid: gates.get(fid),
                            score_for=lambda i: scores.get(i))

    def succeeded(self) -> list[FusionAttempt]:
        return [FusionAttempt(plan=p, reason_code=ReasonCode.OK, artifact_digest=digest_for(p.fusion_id))
                for p in self.plans]

    def test_a_clearly_better_fusion_is_selected(self) -> None:
        fid = self.plans[0].fusion_id
        decision = self.selector({fid: 0.95, "standalone-a": 0.80}).select(
            self.plans, self.succeeded(), standalone_ids=["standalone-a"])
        self.assertEqual(decision.outcome, Outcome.FUSED)
        self.assertEqual(decision.selected_id, fid)
        self.assertEqual(decision.selected_kind, "fusion")
        self.assertEqual(decision.comparison_digest, self.rule.digest)
        self.assertFalse(decision.promotion_allowed, "selection never authorises promotion")

    def test_a_fusion_that_does_not_beat_the_margin_is_not_selected(self) -> None:
        fid = self.plans[0].fusion_id
        decision = self.selector({fid: 0.805, "standalone-a": 0.80}).select(
            self.plans, self.succeeded(), standalone_ids=["standalone-a"])
        self.assertEqual(decision.outcome, Outcome.NO_MERGE)
        self.assertEqual(decision.no_merge_reason, NoMergeReason.STANDALONE_IS_BETTER)
        self.assertTrue(any("preregistered" in r for r in decision.reasons))

    def test_no_feasible_plan_gives_an_explicit_no_merge(self) -> None:
        decision = self.selector({}).select([], [], standalone_ids=[],
                                            plan_reasons=["nothing applied to the base"])
        self.assertEqual(decision.outcome, Outcome.NO_MERGE)
        self.assertEqual(decision.no_merge_reason, NoMergeReason.NO_COMPATIBLE_PAIR)
        self.assertIn("nothing applied to the base", decision.reasons)

    def test_all_merges_failing_gives_an_explicit_no_merge(self) -> None:
        failed = [FusionAttempt(plan=p, reason_code=ReasonCode.OOM, detail="out of memory")
                  for p in self.plans]
        decision = self.selector({}).select(self.plans, failed, standalone_ids=[])
        self.assertEqual(decision.no_merge_reason, NoMergeReason.ALL_MERGES_FAILED)
        self.assertTrue(any("OOM" in r for r in decision.reasons))

    def test_a_safety_regression_excludes_a_fusion_however_good_its_quality(self) -> None:
        fid = self.plans[0].fusion_id
        gates = {fid: gate(metrics=(metric("safety", "FAIL"),))}
        decision = self.selector({fid: 0.99, "standalone-a": 0.10}, gates).select(
            self.plans, self.succeeded(), standalone_ids=["standalone-a"])
        self.assertEqual(decision.outcome, Outcome.NO_MERGE)
        self.assertEqual(decision.no_merge_reason, NoMergeReason.SAFETY_GATE_NOT_PASSED)
        self.assertTrue(any("safety regression" in r for r in decision.reasons))

    def test_an_unpassed_critical_metric_excludes_a_fusion(self) -> None:
        fid = self.plans[0].fusion_id
        gates = {fid: gate(metrics=(metric("quality", "INCONCLUSIVE", critical=True),))}
        decision = self.selector({fid: 0.99}, gates).select(
            self.plans, self.succeeded(), standalone_ids=[])
        self.assertEqual(decision.outcome, Outcome.NO_MERGE)
        self.assertTrue(any("critical metric" in r for r in decision.reasons))

    def test_a_fusion_without_a_dev_evaluation_is_not_eligible(self) -> None:
        decision = self.selector({self.plans[0].fusion_id: 0.99}, {}).select(
            self.plans, self.succeeded(), standalone_ids=[])
        self.assertEqual(decision.outcome, Outcome.NO_MERGE)
        self.assertTrue(any("no dev evaluation" in r for r in decision.reasons))

    def test_selection_refuses_to_read_a_release_stage_gate(self) -> None:
        """The holdout stays sealed until after selection."""
        fid = self.plans[0].fusion_id
        gates = {fid: gate(stage="release")}
        with self.assertRaises(PolicyViolation) as cm:
            self.selector({fid: 0.99}, gates).select(self.plans, self.succeeded(), standalone_ids=[])
        self.assertIn("dev-stage gates", str(cm.exception))

    def test_the_comparison_rule_cannot_disable_the_safety_requirement(self) -> None:
        with self.assertRaises(PolicyViolation):
            ComparisonRule(primary_metric="q", require_no_safety_regression=False)
        with self.assertRaises(InvariantViolation):
            ComparisonRule(primary_metric="q", min_improvement=-0.5)

    def test_the_decision_digest_pins_the_rule_that_produced_it(self) -> None:
        fid = self.plans[0].fusion_id
        strict = SelectFusion(worker=None, base_id="art-base", output_root=Path("/tmp/s10"),
                              rule=ComparisonRule(primary_metric="q", min_improvement=0.5),
                              gate_for=lambda f: gate(), score_for=lambda i: 0.9)
        lenient = SelectFusion(worker=None, base_id="art-base", output_root=Path("/tmp/s10"),
                               rule=ComparisonRule(primary_metric="q", min_improvement=0.0),
                               gate_for=lambda f: gate(), score_for=lambda i: 0.9)
        a = strict.select(self.plans, self.succeeded(), standalone_ids=[])
        b = lenient.select(self.plans, self.succeeded(), standalone_ids=[])
        self.assertNotEqual(a.comparison_digest, b.comparison_digest,
                            "a changed rule must be visible in the decision")


class S10_T07_HoldoutAndPromotion(unittest.TestCase):
    """[S10-T07] The holdout confirms, never chooses; promotion still needs a bound approval."""

    def setUp(self) -> None:
        base = profile()
        matrix = compatibility_matrix([manifest("d1", ["layer.0"]), manifest("d2", ["layer.1"])], base)
        self.plans, _ = plan_fusions(matrix, strategies=["linear"])
        self.matrix = matrix
        fid = self.plans[0].fusion_id
        selector = SelectFusion(worker=None, base_id="art-base", output_root=Path("/tmp/s10"),
                                rule=ComparisonRule(primary_metric="q"),
                                gate_for=lambda f: gate(), score_for=lambda i: 0.9 if i == fid else 0.1)
        attempts = [FusionAttempt(plan=p, reason_code=ReasonCode.OK,
                                  artifact_digest=digest_for(p.fusion_id)) for p in self.plans]
        self.decision = selector.select(self.plans, attempts, standalone_ids=["standalone-a"])
        self.assertEqual(self.decision.outcome, Outcome.FUSED)

    def test_a_passing_holdout_confirms_the_selection(self) -> None:
        confirmed = SelectFusion.confirm_on_holdout(self.decision, gate(stage="release"))
        self.assertTrue(confirmed.holdout_confirmed)
        self.assertEqual(confirmed.outcome, Outcome.FUSED)

    def test_a_failing_holdout_blocks_the_selection(self) -> None:
        blocked = SelectFusion.confirm_on_holdout(
            self.decision, gate(GateStatus.FAIL, stage="release"))
        self.assertEqual(blocked.outcome, Outcome.BLOCKED)
        self.assertFalse(blocked.holdout_confirmed)
        self.assertTrue(any("does not proceed to promotion" in r for r in blocked.reasons))

    def test_a_dev_gate_cannot_confirm_the_holdout(self) -> None:
        with self.assertRaises(PolicyViolation):
            SelectFusion.confirm_on_holdout(self.decision, gate(stage="dev"))

    def test_promotion_requires_confirmation_and_a_bound_approval(self) -> None:
        release = gate(stage="release")
        ok, why = SelectFusion.may_promote(self.decision, release, None)
        self.assertFalse(ok)
        self.assertIn("not been confirmed", why)

        confirmed = SelectFusion.confirm_on_holdout(self.decision, release)
        ok, why = SelectFusion.may_promote(confirmed, release, None)
        self.assertFalse(ok, "a confirmed selection without approval is still not promotable")

        approval = ApprovalRecord(approval_id="apr-1", decision_digest=release.digest,
                                  approver_id="owner-1", approver_role="owner")
        ok, why = SelectFusion.may_promote(confirmed, release, approval)
        self.assertTrue(ok, why)

    def test_an_approval_for_another_decision_does_not_carry_over(self) -> None:
        release = gate(stage="release")
        confirmed = SelectFusion.confirm_on_holdout(self.decision, release)
        stale = ApprovalRecord(approval_id="apr-1", decision_digest="sha256:" + "f" * 64,
                               approver_id="owner-1", approver_role="owner")
        ok, _ = SelectFusion.may_promote(confirmed, release, stale)
        self.assertFalse(ok)

    def test_a_no_merge_decision_is_never_promotable(self) -> None:
        from dataclasses import replace
        no_merge = SelectionDecision_no_merge()
        ok, why = SelectFusion.may_promote(no_merge, gate(stage="release"), None)
        self.assertFalse(ok)
        self.assertIn("nothing to promote", why)

    def test_the_report_carries_lineage_settings_evidence_and_rollback(self) -> None:
        report = fusion_report(self.decision, self.matrix)
        self.assertEqual(report["lineage"]["base_id"], "art-base")
        self.assertEqual(report["decision"]["comparison_digest"], self.decision.comparison_digest)
        self.assertTrue(report["rollback"]["pointer_preserved"])
        self.assertIn("compatibility", report)
        self.assertEqual(json.loads(json.dumps(report)), report)
        self.assertTrue(report["report_digest"].startswith("sha256:"))


def SelectionDecision_no_merge():
    from llm_optimizer.application.select_fusion import SelectionDecision
    return SelectionDecision(
        outcome=Outcome.NO_MERGE, comparison_digest=BASE_DIGEST, base_id="art-base",
        selected_id=None, selected_kind=None, no_merge_reason=NoMergeReason.NO_APPLICABLE_DELTA,
        attempts=(), considered_standalone=(), reasons=("nothing applied",))
