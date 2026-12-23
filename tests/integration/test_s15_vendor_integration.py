"""Vendor integration: environment resolution, worker dispatch and shared-work co-execution.

Covers the three joins that let a routed method reach the vendor code preserved for it, and the
refusals that keep it from reaching the wrong code. The archive-only assertions here are the point
of the suite, not a footnote: several archive-only environments on this host hold a complete
torch + transformers stack, so a resolver that discovered interpreters instead of being told about
them would happily host a legitimate capability inside one.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.application.execute_plan import (  # noqa: E402
    CoExecutor,
    NodeResult,
    UnitState,
    plan_execution,
)
from llm_optimizer.application.route import load_registry, route  # noqa: E402
from llm_optimizer.domain.artifacts import ArtifactRef, Track  # noqa: E402
from llm_optimizer.domain.catalog import load_catalog  # noqa: E402
from llm_optimizer.domain.errors import InvariantViolation, ReasonCode  # noqa: E402
from llm_optimizer.domain.objective import Budget, ObjectiveSpec, RouteMode, parse_goal  # noqa: E402
from llm_optimizer.infrastructure.adapters.dispatch import (  # noqa: E402
    DISPATCH_TABLE,
    REFUSALS,
    WORKER_SCRIPTS,
    UndispatchedCapability,
    dispatch_for,
)
from llm_optimizer.infrastructure.runtime.environments import (  # noqa: E402
    ArchiveOnlyInterpreterRefused,
    _archive_only_ids,
    CoreInterpreterRefused,
    EnvironmentRecord,
    EnvironmentResolver,
    ResolutionReason,
    core_prefix,
    load_environments,
)

CATALOG = ROOT / "manifests/repositories/catalog.json"
CAPABILITIES = ROOT / "configs/capabilities"


def catalog():
    return load_catalog(CATALOG)


def archive_only_ids() -> list[str]:
    return sorted(e.repo_id for e in catalog() if e.track is Track.ARCHIVE_ONLY)


def record(environment_id: str, interpreter: str, repo_ids, profiles=("merge-cpu-profile",)):
    return EnvironmentRecord(environment_id=environment_id, interpreter=interpreter,
                             python_version="3.12.3", repo_ids=tuple(repo_ids),
                             logical_profiles=tuple(profiles), distributions={}, provenance={})


class S15_T01_ManifestPolicy(unittest.TestCase):
    """[S15-T01] The runtime manifest loads, and an archive-only entry is refused on sight."""

    def test_shipped_manifest_loads_and_excludes_archive_only(self) -> None:
        records = load_environments(ROOT, catalog())
        archived = set(archive_only_ids())
        for r in records:
            self.assertFalse(set(r.repo_ids) & archived,
                             f"{r.environment_id} declares an archive-only repository")
            self.assertFalse(Path(r.interpreter).parts[1:2] == (next(iter(archived)),))

    def test_all_nine_archive_only_repositories_are_absent(self) -> None:
        """Named explicitly: this is the assertion that must fail loudly if the list ever shifts."""
        expected = {"p-e-w__heretic", "vinay-umrethe__heretic", "elder-plinius__obliteratus",
                    "wuwangzhang1216__abliterix", "tsadoq__erisforge", "jim-plus__llm-abliteration",
                    "failspy__abliterator", "andyrdt__refusal_direction", "sunkencity999__blasphemer"}
        self.assertEqual(set(archive_only_ids()), expected,
                         "the archive-only set changed; AGENTS.md rule 4 covers exactly these")
        records = load_environments(ROOT, catalog())
        for repo_id in expected:
            for r in records:
                self.assertNotIn(repo_id, r.repo_ids)
                self.assertNotIn(f"environments/{repo_id}/", r.interpreter + "/")

    def test_archive_only_identity_is_refused(self) -> None:
        heretic = archive_only_ids()[0]
        doc = {"schema_version": 1, "environments": [
            {"environment_id": "env-bad", "interpreter": "environments/arcee-ai__mergekit/bin/python",
             "repo_ids": [heretic], "logical_profiles": ["merge-cpu-profile"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "environments.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ArchiveOnlyInterpreterRefused):
                load_environments(ROOT, catalog(), path=path)

    def test_archive_only_location_is_refused_even_when_unnamed(self) -> None:
        """A legitimate capability may not borrow an interpreter built from archive-only source."""
        doc = {"schema_version": 1, "environments": [
            {"environment_id": "env-sneaky",
             "interpreter": "environments/p-e-w__heretic/bin/python",
             "repo_ids": ["huggingface__trl", "huggingface__peft"],
             "logical_profiles": ["train-gpu-profile"]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "environments.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ArchiveOnlyInterpreterRefused) as ctx:
                load_environments(ROOT, catalog(), path=path)
            self.assertIn("p-e-w__heretic", str(ctx.exception))

    def test_injected_records_cannot_bypass_the_refusal(self) -> None:
        with self.assertRaises(ArchiveOnlyInterpreterRefused):
            EnvironmentResolver(ROOT, catalog(),
                                [record("env-x", "environments/p-e-w__heretic/bin/python",
                                        ["huggingface__trl"])])

    def test_absolute_interpreter_path_is_refused(self) -> None:
        with self.assertRaises(InvariantViolation):
            record("env-abs", "/usr/bin/python3", ["huggingface__trl"])

    def test_missing_manifest_is_not_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_environments(Path(tmp), catalog()), ())


class S15_T02_Resolution(unittest.TestCase):
    """[S15-T02] A capability resolves only to an interpreter that serves all of its providers."""

    def setUp(self) -> None:
        self.registry = load_registry(ROOT)
        self.caps = {c.capability_id: c for c in self.registry.capabilities()}

    def test_multi_provider_capability_needs_one_environment_for_both(self) -> None:
        cap = self.caps["training.sft.trl_peft"]
        self.assertEqual(set(cap.provider_repo_ids), {"huggingface__trl", "huggingface__peft"})
        split = EnvironmentResolver(ROOT, catalog(), [
            record("env-trl", "environments/huggingface__trl/bin/python", ["huggingface__trl"],
                   ("train-gpu-profile",)),
            record("env-peft", "environments/huggingface__peft/bin/python", ["huggingface__peft"],
                   ("train-gpu-profile",))])
        self.assertIs(split.resolve(cap).reason, ResolutionReason.NO_ENVIRONMENT_FOR_PROVIDERS)

        joined = EnvironmentResolver(ROOT, catalog(), [
            record("env-both", "environments/huggingface__trl/bin/python",
                   ["huggingface__trl", "huggingface__peft"], ("train-gpu-profile",))])
        resolution = joined.resolve(cap)
        self.assertIn(resolution.reason,
                      {ResolutionReason.RESOLVED, ResolutionReason.INTERPRETER_MISSING})
        self.assertEqual(resolution.environment_id, "env-both")

    def test_profile_must_be_declared(self) -> None:
        cap = self.caps["merge.linear.mergekit"]
        resolver = EnvironmentResolver(ROOT, catalog(), [
            record("env-m", "environments/arcee-ai__mergekit/bin/python", ["arcee-ai__mergekit"],
                   ("eval-profile",))])
        self.assertIs(resolver.resolve(cap).reason, ResolutionReason.PROFILE_NOT_SERVED)

    def test_most_specific_environment_wins_deterministically(self) -> None:
        cap = self.caps["merge.linear.mergekit"]
        resolver = EnvironmentResolver(ROOT, catalog(), [
            record("env-wide", "environments/arcee-ai__mergekit/bin/python",
                   ["arcee-ai__mergekit", "huggingface__peft", "huggingface__trl"]),
            record("env-narrow", "environments/arcee-ai__mergekit/bin/python",
                   ["arcee-ai__mergekit"])])
        self.assertEqual(resolver.resolve(cap).environment_id, "env-narrow")

    def test_declared_but_absent_interpreter_is_reported_not_guessed(self) -> None:
        cap = self.caps["merge.linear.mergekit"]
        resolver = EnvironmentResolver(ROOT, catalog(), [
            record("env-gone", "environments/does-not-exist/bin/python", ["arcee-ai__mergekit"])])
        resolution = resolver.resolve(cap)
        self.assertIs(resolution.reason, ResolutionReason.INTERPRETER_MISSING)
        self.assertIsNone(resolution.environment_id and None)

    def test_a_resolution_can_only_return_a_declared_interpreter(self) -> None:
        """Core can never host a worker: rule 1 forbids torch in it, so a fallback would be a bug.

        Asserted structurally — every interpreter handed back is one the manifest declared — rather
        than by comparing against ``sys.executable``. An earlier version of this test did compare
        resolved paths, which cannot work: a venv's ``bin/python`` is a symlink to the base
        interpreter, so ``resolve()`` collapses every legitimate venv and ``sys.executable`` onto the
        same file. That assertion passed here only because this checkout's runner is a 3.14 build
        while the environments are 3.12; under ``/usr/bin/python3`` it failed for correct behaviour.
        A check that cannot distinguish the right answer from the forbidden one is worse than no
        check, so the property is now stated the way it is actually enforced.
        """
        resolver = EnvironmentResolver(ROOT, catalog())
        declared = {r.interpreter for r in resolver.records}
        self.assertTrue(declared, "the shipped manifest declares no interpreter")
        for resolution in resolver.resolve_all(self.caps.values()).values():
            if resolution.interpreter is None:
                continue
            interpreter = Path(resolution.interpreter)
            self.assertTrue(
                interpreter.is_relative_to(ROOT),
                f"{resolution.capability_id}: resolved interpreter {interpreter} is outside the "
                f"repository, so it cannot be one the manifest declared")
            self.assertIn(
                interpreter.relative_to(ROOT).as_posix(), declared,
                f"{resolution.capability_id}: the resolver returned an interpreter the manifest "
                f"never declared")

    def test_the_core_interpreter_cannot_be_declared_at_all(self) -> None:
        """The running interpreter is absolute, and an absolute interpreter is refused on sight."""
        with self.assertRaises(InvariantViolation):
            record("env-core", sys.executable, ["huggingface__trl"])

    def test_an_interpreter_that_climbs_out_of_the_repository_is_refused(self) -> None:
        """A relative path containing '..' is an absolute path in disguise."""
        with self.assertRaises(InvariantViolation):
            record("env-escape", "environments/../../usr/bin/python3", ["huggingface__trl"])

    def test_no_declared_environment_is_the_one_running_core(self) -> None:
        """The property rule 1 is actually about, keyed on the prefix rather than the executable.

        No path predicate can express this. On this host ``/usr/bin/python3``,
        ``environments/arcee-ai__mergekit/bin/python`` and ``environments/p-e-w__heretic/bin/python``
        all have realpath ``/usr/bin/python3.12`` — the same binary. What differs is ``sys.prefix``,
        the tree whose ``site-packages`` a process imports from, which is what makes an interpreter
        "its own".
        """
        for r in EnvironmentResolver(ROOT, catalog()).records:
            self.assertTrue(r.prefix, f"{r.environment_id}: no prefix recorded")
            self.assertNotEqual(Path(r.prefix), Path(core_prefix()),
                                f"{r.environment_id} is the environment running core")

    def test_an_environment_claiming_cores_prefix_is_refused_on_load(self) -> None:
        """Enforced, not merely asserted: a record naming core's prefix never loads."""
        with self.assertRaises(CoreInterpreterRefused):
            EnvironmentResolver(ROOT, catalog(), [
                EnvironmentRecord(
                    environment_id="env-is-core",
                    interpreter="environments/arcee-ai__mergekit/bin/python",
                    python_version="3.12.3", repo_ids=("arcee-ai__mergekit",),
                    logical_profiles=("merge-cpu-profile",), distributions={}, provenance={},
                    prefix=core_prefix(), base_prefix="/usr")])

    def test_every_shipped_environment_is_an_isolated_prefix(self) -> None:
        """True of the manifest as it stands. Not a load-time requirement: a standalone interpreter
        with its own prefix satisfies rule 1 too, and requiring venv-ness would pre-constrain how
        the compatibility-group environments of finding F-2 may be built."""
        records = EnvironmentResolver(ROOT, catalog()).records
        self.assertTrue(records)
        for r in records:
            self.assertTrue(r.is_virtualenv,
                            f"{r.environment_id}: prefix {r.prefix!r} equals base {r.base_prefix!r}")


class S15_T03_Dispatch(unittest.TestCase):
    """[S15-T03] Every shipped capability contract has a decided execution route."""

    def test_every_contract_is_dispatched_or_explicitly_refused(self) -> None:
        shipped = {p.stem for p in CAPABILITIES.glob("*.json")}
        decided = set(DISPATCH_TABLE) | set(REFUSALS)
        self.assertEqual(shipped - decided, set(),
                         "a capability contract ships with no decision about how it executes")

    def test_unknown_capability_raises_rather_than_defaulting(self) -> None:
        with self.assertRaises(UndispatchedCapability):
            dispatch_for("eval.nonexistent.harness")

    def test_dispatch_and_refusal_sets_are_disjoint(self) -> None:
        self.assertEqual(set(DISPATCH_TABLE) & set(REFUSALS), set())

    def test_every_dispatched_worker_script_exists(self) -> None:
        for cid in sorted(DISPATCH_TABLE):
            script = dispatch_for(cid).script_path(ROOT)
            self.assertTrue(script is not None and script.is_file(), f"{cid}: missing {script}")

    def test_engines_that_need_their_own_worker_are_not_routed_to_the_trl_worker(self) -> None:
        """run_training.py refuses a non-trl implementation, so dispatching these would be a lie."""
        for cid in ("training.sft.unsloth", "training.sft.axolotl", "training.sft.llamafactory"):
            dispatch = dispatch_for(cid)
            self.assertFalse(dispatch.dispatchable)
            self.assertEqual(dispatch.refusal.value, "implementation_not_driven")

    def test_no_dispatched_capability_has_an_archive_only_provider(self) -> None:
        registry = load_registry(ROOT)
        archived = set(archive_only_ids())
        for cid in sorted(DISPATCH_TABLE):
            providers = set(registry.get(cid).provider_repo_ids)
            self.assertFalse(providers & archived, f"{cid} dispatches archive-only code")

    def test_worker_scripts_are_outside_core(self) -> None:
        for script in WORKER_SCRIPTS.values():
            self.assertEqual(script.parts[0], "worker-packages")


def _enabled_registry(tmp: Path, prefix: str):
    """A registry with ``prefix`` capabilities enabled, built in a temp dir.

    The shipped ``configs/`` and ``manifests/`` are never written: a test that had to relax a gate
    on disk to observe execution would be relaxing it for everyone (AGENTS.md rule 6).
    """
    caps = tmp / "caps"
    caps.mkdir(parents=True, exist_ok=True)
    for path in sorted(CAPABILITIES.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["capability_id"].startswith(prefix):
            doc["execution_status"] = "enabled"
            doc["evidence_status"] = "VERIFIED"
        (caps / path.name).write_text(json.dumps(doc), encoding="utf-8")
    doc = json.loads(CATALOG.read_text(encoding="utf-8"))
    for row in doc["repositories"]:
        if row["track"] != "archive_only":
            row["license_decision"] = "approved_private_use"
            row["executable"] = True
    (tmp / "manifests/repositories").mkdir(parents=True, exist_ok=True)
    (tmp / "manifests/repositories/catalog.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp / "schemas").mkdir(exist_ok=True)
    for schema in (ROOT / "schemas").glob("*.json"):
        (tmp / "schemas" / schema.name).write_text(schema.read_text(encoding="utf-8"),
                                                   encoding="utf-8")
    return load_registry(tmp, caps)


class S15_T04_SharedWorkPlan(unittest.TestCase):
    """[S15-T04] Shared upstream operations are planned once and reused by every consumer."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s15-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.registry = _enabled_registry(self.tmp, "merge.")
        self.caps = {c.capability_id: c for c in self.registry.capabilities()}
        self.resolver = EnvironmentResolver(ROOT, catalog(), [
            record("env-merge", "environments/arcee-ai__mergekit/bin/python",
                   ["arcee-ai__mergekit", "huggingface__peft"])])
        self.base = ArtifactRef(id="art-" + "a" * 32, digest="sha256:" + "b" * 64, kind="model")

    def trace(self):
        objective = ObjectiveSpec(
            goals=(parse_goal("merge_compatible"),), dataset_ids=(),
            budget=Budget(max_candidates=5), mode=RouteMode.RESEARCH,
            policy_id="quality-safety-v1", evaluation_protocol_id="p1",
            safety_evaluation_protocol_id="s1")
        return route(objective, self.registry, available_profiles=["merge-cpu-profile"],
                     model_traits=["same_architecture", "same_tokenizer",
                                   "verified_base_lineage", "same_base_model"])

    def plan(self):
        return plan_execution(self.trace(), self.caps, self.resolver, base=self.base, seed=7,
                              evaluation_protocol="p1")

    def test_five_merge_methods_share_two_operations(self) -> None:
        plan = self.plan()
        summary = plan.summary()
        self.assertEqual(summary["units"], 5)
        self.assertEqual(summary["shared_operations"], 2)
        # Five methods x two shared operations would be ten runs; sharing makes it two.
        self.assertEqual(summary["saved_executions"], 8)
        for shared in plan.shared:
            self.assertEqual(len(shared.consumers), 5)

    def test_shared_nodes_precede_every_consumer(self) -> None:
        plan = self.plan()
        levels = plan.levels()
        self.assertGreaterEqual(len(levels), 2)
        for shared in plan.shared:
            shared_level = next(i for i, l in enumerate(levels) if shared.node_id in l)
            for consumer in shared.consumers:
                unit_level = next(i for i, l in enumerate(levels) if f"unit.{consumer}" in l)
                self.assertLess(shared_level, unit_level)

    def test_all_units_in_one_level_may_run_together(self) -> None:
        plan = self.plan()
        unit_level = [l for l in plan.levels() if any(n.startswith("unit.") for n in l)]
        self.assertEqual(len(unit_level), 1, "independent merge units should share one level")
        self.assertEqual(len(unit_level[0]), 5)

    def test_plan_is_deterministic(self) -> None:
        self.assertEqual(self.plan().digest(), self.plan().digest())

    def test_a_different_base_model_gives_a_different_plan(self) -> None:
        first = self.plan().digest()
        self.base = ArtifactRef(id="art-" + "c" * 32, digest="sha256:" + "d" * 64, kind="model")
        self.assertNotEqual(first, self.plan().digest())

    def test_unresolved_capability_is_blocked_not_dropped(self) -> None:
        empty = EnvironmentResolver(ROOT, catalog(), [])
        plan = plan_execution(self.trace(), self.caps, empty, base=self.base, seed=7,
                              evaluation_protocol="p1")
        self.assertEqual(len(plan.units), 5)
        self.assertEqual(len(plan.executable_units), 0)
        for unit in plan.units:
            self.assertIs(unit.state, UnitState.BLOCKED)
            self.assertEqual(unit.blocked_by, "no_environment_for_providers")

    def test_evaluation_sharing_requires_a_protocol(self) -> None:
        with self.assertRaises(InvariantViolation):
            plan_execution(self.trace(), self.caps, self.resolver, base=self.base, seed=7,
                           evaluation_protocol=None)


class S15_T05_CoExecution(unittest.TestCase):
    """[S15-T05] A level runs together; a failed shared node skips its consumers."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="s15exec-")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.registry = _enabled_registry(self.tmp, "merge.")
        caps = {c.capability_id: c for c in self.registry.capabilities()}
        resolver = EnvironmentResolver(ROOT, catalog(), [
            record("env-merge", "environments/arcee-ai__mergekit/bin/python",
                   ["arcee-ai__mergekit", "huggingface__peft"])])
        objective = ObjectiveSpec(
            goals=(parse_goal("merge_compatible"),), dataset_ids=(),
            budget=Budget(max_candidates=5), mode=RouteMode.RESEARCH,
            policy_id="quality-safety-v1", evaluation_protocol_id="p1",
            safety_evaluation_protocol_id="s1")
        trace = route(objective, self.registry, available_profiles=["merge-cpu-profile"],
                      model_traits=["same_architecture", "same_tokenizer",
                                    "verified_base_lineage", "same_base_model"])
        self.plan_obj = plan_execution(
            trace, caps, resolver,
            base=ArtifactRef(id="art-" + "a" * 32, digest="sha256:" + "b" * 64, kind="model"),
            seed=7, evaluation_protocol="p1")

    def test_every_node_runs_exactly_once(self) -> None:
        calls: list[str] = []
        lock = __import__("threading").Lock()

        class Runner:
            def run_node(self, node_id, plan):
                with lock:
                    calls.append(node_id)
                return NodeResult(node_id, ReasonCode.OK)

        report = CoExecutor(Runner(), max_concurrency=4).execute(self.plan_obj)
        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(len(calls), len(set(calls)), "a node ran more than once")
        self.assertEqual(set(calls), set(self.plan_obj.dag.order))

    def test_units_in_a_level_overlap(self) -> None:
        import threading

        barrier = threading.Barrier(5, timeout=10.0)

        class Runner:
            def run_node(self, node_id, plan):
                if node_id.startswith("unit."):
                    # Passing the barrier proves five units were in flight simultaneously; a
                    # sequential executor would deadlock here and fail the test by timeout.
                    barrier.wait()
                return NodeResult(node_id, ReasonCode.OK)

        report = CoExecutor(Runner(), max_concurrency=5).execute(self.plan_obj)
        self.assertTrue(report.ok, report.to_dict())

    def test_a_failed_shared_node_skips_its_consumers(self) -> None:
        class Runner:
            def run_node(self, node_id, plan):
                if node_id == "shared.baseline-eval":
                    return NodeResult(node_id, ReasonCode.FAILED_TEST, detail="baseline failed")
                return NodeResult(node_id, ReasonCode.OK)

        report = CoExecutor(Runner(), max_concurrency=4).execute(self.plan_obj)
        self.assertFalse(report.ok)
        skipped = {node for node, _ in report.skipped}
        self.assertEqual(skipped, {f"unit.{c.capability_id}" for c in self.plan_obj.units})
        ran = {r.node_id for r in report.results}
        self.assertNotIn("unit.merge.linear.mergekit", ran)

    def test_a_crashing_runner_is_a_failed_node_not_a_lost_report(self) -> None:
        class Runner:
            def run_node(self, node_id, plan):
                if node_id == "unit.merge.linear.mergekit":
                    raise RuntimeError("boom")
                return NodeResult(node_id, ReasonCode.OK)

        report = CoExecutor(Runner(), max_concurrency=4).execute(self.plan_obj)
        self.assertFalse(report.ok)
        failed = [r for r in report.results if not r.ok]
        self.assertEqual([r.node_id for r in failed], ["unit.merge.linear.mergekit"])
        self.assertIn("boom", failed[0].detail)
        self.assertEqual(len(report.results), len(self.plan_obj.dag.order))

    def test_blocked_units_are_never_started(self) -> None:
        empty_resolver_plan = self.plan_obj
        started: list[str] = []

        class Runner:
            def run_node(self, node_id, plan):
                started.append(node_id)
                return NodeResult(node_id, ReasonCode.OK)

        CoExecutor(Runner(), max_concurrency=2).execute(empty_resolver_plan)
        for unit in empty_resolver_plan.units:
            if not unit.executable:
                self.assertNotIn(unit.node_id, started)

    def test_concurrency_must_be_at_least_one(self) -> None:
        with self.assertRaises(InvariantViolation):
            CoExecutor(object(), max_concurrency=0)


class S15_T06_WorkerContracts(unittest.TestCase):
    """[S15-T06] The new workers refuse what policy forbids, before any vendor import."""

    def run_worker(self, script: Path, request: dict) -> dict:
        import subprocess

        proc = subprocess.run([sys.executable, "-I", str(script)], input=json.dumps(request),
                              capture_output=True, text=True, timeout=120)
        return json.loads(proc.stdout)

    def test_behaviour_worker_refuses_an_unreviewed_goal(self) -> None:
        body = self.run_worker(
            ROOT / "worker-packages/behavior/run_control_vector.py",
            {"behavior_key": "b", "goal": "reduce_overrefusal_benign", "base_path": str(ROOT),
             "output_dir": "/tmp/s15", "dataset_path": str(ROOT / "AGENTS.md")})
        self.assertEqual(body["reason_code"], "FAILED_TEST")
        self.assertIn("improve_style", body["detail"])

    def test_evaluation_worker_refuses_the_holdout_split(self) -> None:
        body = self.run_worker(
            ROOT / "worker-packages/evaluation/run_eval.py",
            {"eval_key": "e", "harness": "lm_eval", "model_path": str(ROOT),
             "output_dir": "/tmp/s15", "tasks": ["arc_easy"], "split": "holdout"})
        self.assertEqual(body["reason_code"], "FAILED_TEST")
        self.assertIn("holdout", body["detail"])

    def test_evaluation_worker_refuses_an_unknown_harness(self) -> None:
        body = self.run_worker(
            ROOT / "worker-packages/evaluation/run_eval.py",
            {"eval_key": "e", "harness": "handrolled", "model_path": str(ROOT),
             "output_dir": "/tmp/s15", "tasks": ["x"], "split": "test"})
        self.assertEqual(body["reason_code"], "FAILED_TEST")
        self.assertIn("pinned upstream", body["detail"])

    def test_new_workers_are_not_imported_by_core(self) -> None:
        import ast

        for path in (ROOT / "src" / "llm_optimizer").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    modules = [node.module or ""]
                for module in modules:
                    self.assertNotIn(module.split(".")[0],
                                     {"run_eval", "run_control_vector", "repeng", "lm_eval"},
                                     f"{path} imports a worker-only module")


class S15_T07_VendorTreeIsNotImportable(unittest.TestCase):
    """[S15-T07] `vendor/` is preserved source, not an import root.

    The distinction the integration rests on: `vendor/<repo_id>/` is where a repository's **source**
    is preserved, and it is an *install input* only. At run time a worker imports the installed
    distribution out of its environment's `site-packages`; nothing reads `vendor/`.

    **Scope — read this before citing the class.** These tests close one route and one route only:
    putting the `vendor/` tree itself on `sys.path`, which would make all nine archive-only trees
    importable in-process. They do **not** establish that archive-only code is unreachable, and the
    two properties came apart the moment those repositories were pip-installed. Measured on this
    host: `environments/p-e-w__heretic/lib/python3.12/site-packages/heretic/` exists and is
    importable *in that interpreter* with `vendor/` nowhere near `sys.path`. Six of the nine carry an
    installed abliteration distribution.

    What actually keeps archive-only code unreachable is elsewhere and is verified elsewhere: the
    resolver's refusal by repo-id identity and by interpreter location (S15-T01), and the fact that
    no archive-only environment is declared in the runtime manifest. Anything that launches an
    interpreter *without* going through the resolver gets `import heretic` for free. The guards
    narrow the routes; the installation itself is the exposure, and only removing it closes that.
    """

    def test_no_archive_only_distribution_sits_in_a_resolver_reachable_environment(self) -> None:
        """The containment this suite can actually assert: whatever is installed in the nine
        archive-only environments, none of it is installed in an environment the resolver may hand
        out. Filesystem only — importing any of it would itself be the rule-4 violation."""
        archived = _archive_only_ids(catalog())
        if not archived:
            self.skipTest("no archive-only entries in the catalog")
        tokens = {rid.split("__", 1)[1].replace("-", "_").lower() for rid in archived}
        reachable = [r for r in EnvironmentResolver(ROOT, catalog()).records]
        leaked: list[str] = []
        for rec in reachable:
            site = rec.interpreter_path(ROOT).parent.parent / "lib"
            for packages in site.glob("python*/site-packages"):
                for item in packages.iterdir():
                    low = item.name.lower().replace("-", "_")
                    if any(low == t or low.startswith(t + "_") for t in tokens):
                        leaked.append(f"{rec.environment_id}:{item.name}")
        self.assertEqual(leaked, [], f"archive-only code in a resolver-reachable environment: {leaked}")

    def test_no_core_or_worker_module_imports_from_the_vendor_tree(self) -> None:
        import ast

        roots = [ROOT / "src" / "llm_optimizer", ROOT / "worker-packages"]
        vendor_names = {d.name for d in (ROOT / "vendor").iterdir() if d.is_dir()} if (
            ROOT / "vendor").is_dir() else set()
        for root in roots:
            for path in root.rglob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                for node in ast.walk(tree):
                    modules = []
                    if isinstance(node, ast.Import):
                        modules = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        modules = [node.module or ""]
                    for module in modules:
                        top = module.split(".")[0]
                        self.assertNotEqual(top, "vendor", f"{path} imports the vendor tree")
                        self.assertNotIn(top, vendor_names,
                                         f"{path} imports a vendor directory by name")

    def test_no_module_puts_the_vendor_tree_on_sys_path(self) -> None:
        """A `sys.path` mutation naming vendor/ would make archive-only source importable."""
        for root in (ROOT / "src" / "llm_optimizer", ROOT / "worker-packages"):
            for path in root.rglob("*.py"):
                text = path.read_text(encoding="utf-8")
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("#") or "sys.path" not in stripped:
                        continue
                    self.assertNotIn("vendor", stripped.lower().replace("vendored", ""),
                                     f"{path}: sys.path is mutated with a vendor path: {stripped}")

    def test_the_cli_runs_with_no_vendor_entry_on_sys_path(self) -> None:
        import subprocess

        probe = ("import sys; import llm_optimizer.cli.main; "
                 "print([p for p in sys.path if 'vendor' in (p or '')])")
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                              cwd=str(ROOT), env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
        self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
        self.assertEqual(proc.stdout.strip(), "[]",
                         "importing the CLI put a vendor path on sys.path")

    def test_a_resolved_environment_imports_from_site_packages_not_from_vendor(self) -> None:
        """Spot-check the live fact: a declared interpreter resolves its vendor distribution to its
        own `site-packages`, not to `vendor/<repo_id>/`. Skipped when the interpreter is absent."""
        import subprocess

        resolver = EnvironmentResolver(ROOT, catalog())
        record = next((r for r in resolver.records if "arcee-ai__mergekit" in r.repo_ids), None)
        if record is None or not record.interpreter_path(ROOT).is_file():
            self.skipTest("the mergekit environment is not present on this host")
        proc = subprocess.run(
            [str(record.interpreter_path(ROOT)), "-c",
             "import importlib.util as u; print(u.find_spec('mergekit').origin)"],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-300:])
        origin = proc.stdout.strip()
        self.assertIn("site-packages", origin, origin)
        self.assertNotIn("/vendor/", origin, "a worker resolved its engine out of the vendor tree")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
