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

from llm_optimizer.domain.errors import InvariantViolation, ReasonCode
from llm_optimizer.infrastructure.adapters.fusion import (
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
