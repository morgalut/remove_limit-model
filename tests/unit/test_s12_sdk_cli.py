"""S12 acceptance tests: SDK, CLI and operational UX.

Test IDs are declared in docs/stages/S12/test_ids.json and referenced from
configs/requirements/traceability.json once the stage lead merges the S12 block.

These tests drive the real CLI and the real SDK: no command is mocked, every exit code asserted
here is the one a shell would see, and the cancellation tests send real signals to real process
groups. Nothing here reaches the network (the suite runs under the offline guard) and nothing
installs or fetches.
"""

from __future__ import annotations

import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from tests._support import ROOT, SRC, load_json

from llm_optimizer.api import ExitReason, LocalOptimizer, Outcome, by_code, exit_reason_table
from llm_optimizer.api.exit_reasons import _SHELL_RESERVED
from llm_optimizer.cli.main import EXAMPLES, IMPLEMENTED_COMMANDS, build_parser, main
from llm_optimizer.domain.artifacts import GateStatus
from llm_optimizer.domain.errors import NetworkDisabledError, ReasonCode
from llm_optimizer.domain.gate import ApprovalRecord, GateDecision, can_promote
from llm_optimizer.domain.registry import Approval, ApprovalDecision
from llm_optimizer.infrastructure.memory.supervisor import group_is_gone
from llm_optimizer.infrastructure.persistence.cas import ContentAddressedStore
from llm_optimizer.infrastructure.persistence.sqlite import SqliteRegistry
from llm_optimizer.infrastructure.schema_validation import load_schema, validate
from llm_optimizer.infrastructure.security.offline import network_disabled

EXAMPLES_DIR = ROOT / "examples"
ENV = dict(os.environ, PYTHONPATH=str(SRC))


def run_cli(*argv: str) -> tuple[int, str, str]:
    """Run the CLI in this process (as ``main()`` does) and capture both streams."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(["--root", str(ROOT), *argv])
    return code, out.getvalue(), err.getvalue()


def run_cli_subprocess(*argv: str, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "llm_optimizer.cli.main", "--root", str(ROOT), *argv],
                          capture_output=True, text=True, timeout=timeout, env=ENV)


def run_script(path: Path, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    """Examples insert ``src`` on sys.path themselves, so ``-I`` is safe and env-independent."""
    return subprocess.run([sys.executable, "-I", str(path), *args],
                          capture_output=True, text=True, timeout=timeout)


def workspace_optimizer(tmp: str, *, actor: str = "tests/S12") -> LocalOptimizer:
    return LocalOptimizer(ROOT, db_path=Path(tmp) / "registry.db",
                          cas_root=Path(tmp) / "artifacts", actor=actor)


def make_source(tmp: str, name: str, body: str) -> Path:
    src = Path(tmp) / name
    src.mkdir(parents=True, exist_ok=True)
    (src / "config.json").write_text('{"architectures": ["FakeForCausalLM"]}\n', encoding="utf-8")
    (src / "weights.txt").write_text(body, encoding="utf-8")
    return src


def pass_decision(candidate_id: str, baseline_id: str) -> GateDecision:
    """A PASS decision, constructed directly.

    The shipped evaluation gate cannot produce one (the safety margin is unapproved, owner
    decision D-07), so the only way to test the *allowed* promotion path at all is to build the
    value object by hand. That is deliberate and is recorded in docs/stages/S12/implementation.md.
    """
    return GateDecision(
        status=GateStatus.PASS, stage="dev", candidate_id=candidate_id, baseline_id=baseline_id,
        evaluator_id="evaluator-fixture", policy_id="quality-safety-v1",
        policy_digest="sha256:" + "a" * 64, protocol_digest="sha256:" + "b" * 64,
        dataset_digest="sha256:" + "c" * 64, metric_decisions=(), reasons=("fixture",),
        reject_reasons=(), bootstrap={"resamples": 2000})


class S12_T01_ExitReasonContract(unittest.TestCase):
    """[S12-T01] the exit-reason set is closed, stable and tells an operator why it stopped."""

    def test_codes_are_unique_and_not_shell_reserved(self):
        codes = [r.code for r in ExitReason]
        self.assertEqual(len(codes), len(set(codes)))
        self.assertEqual(set(codes) & _SHELL_RESERVED, set())
        self.assertTrue(all(0 <= c <= 125 for c in codes), codes)

    def test_every_code_round_trips_and_is_documented(self):
        for reason in ExitReason:
            self.assertIs(by_code(reason.code), reason)
            self.assertTrue(reason.summary.strip(), reason)
            self.assertEqual(reason.label, reason.name.lower())
        with self.assertRaises(KeyError):
            by_code(999)

    def test_reason_codes_come_from_the_worker_taxonomy_only(self):
        mapped = {r.reason_code for r in ExitReason if r.reason_code is not None}
        self.assertTrue(mapped <= set(ReasonCode), mapped)
        # The three transient-or-not semantics must agree with the domain rule.
        self.assertEqual({r.name for r in ExitReason if r.retryable}, {"TIMEOUT", "OOM"})

    def test_unmapped_reasons_are_exactly_the_documented_ones(self):
        unmapped = {r.name for r in ExitReason if r.reason_code is None}
        self.assertEqual(unmapped, {"USAGE", "INVALID_CONFIG", "APPROVAL_REQUIRED", "NOT_FOUND",
                                    "POLICY_REFUSED", "NOTHING_RUNNABLE"})

    def test_contract_command_publishes_the_same_table(self):
        code, out, _ = run_cli("contract", "--json")
        self.assertEqual(code, 0)
        published = json.loads(out)["data"]["exit_reasons"]
        self.assertEqual(published, exit_reason_table())
        self.assertEqual([r["exit_code"] for r in published],
                         sorted(r["exit_code"] for r in published))

    def test_outcome_exit_code_is_the_only_source_of_the_status(self):
        outcome = Outcome("x", ExitReason.LICENSE_BLOCKED, "nope", causes=("a",), remedy="b")
        self.assertEqual(outcome.exit_code, ExitReason.LICENSE_BLOCKED.code)
        self.assertFalse(outcome.ok)
        body = outcome.to_dict()
        self.assertEqual(body["exit_code"], outcome.exit_code)
        self.assertEqual(body["exit_reason"], "license_blocked")
        self.assertEqual(body["reason_code"], "LICENSE_BLOCKED")
        self.assertIn("nope", outcome.render_text())
        self.assertIn("cause: a", outcome.render_text())


class S12_T02_AdvertisedCommands(unittest.TestCase):
    """[S12-T02] every advertised command exists, runs and ends with a documented exit code."""

    def test_registered_equals_implemented(self):
        parser = build_parser()
        sub = next(a for a in parser._actions if a.dest == "command")
        registered = set()
        for name, sp in sub.choices.items():
            nested = [a for a in sp._actions if getattr(a, "choices", None) and a.dest.endswith("_command")]
            if nested:
                registered |= {f"{name} {n}" for n in nested[0].choices}
            else:
                registered.add(name)
        self.assertEqual(registered, set(IMPLEMENTED_COMMANDS))

    def test_spec_mandated_commands_are_all_present(self):
        for name in ("plan", "run", "status", "report", "promote", "rollback", "doctor"):
            self.assertIn(name, IMPLEMENTED_COMMANDS, f"spec S12 requires `llmopt {name}`")

    def test_every_command_has_examples_and_help(self):
        for name in IMPLEMENTED_COMMANDS:
            self.assertIn(name, EXAMPLES, f"{name} is advertised with no worked example")
            self.assertTrue(EXAMPLES[name])
            proc = run_cli_subprocess(*name.split(), "--help")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            for line in EXAMPLES[name]:
                self.assertIn(line, proc.stdout, f"{name} help does not show its documented example")

    def test_no_command_is_a_stub(self):
        """A command that cannot do its job must still answer with a reason, never a traceback."""
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "absent.db")
            invocations = [
                ("version",), ("contract",), ("doctor",), ("catalog", "list"),
                ("stage", "status", "--stage", "S12"),
                ("plan", "--goal", "evaluate"), ("run", "--goal", "evaluate", "--dry-run"),
                ("status", "--db", db), ("report", "--db", db),
                ("promote", "--db", db, "--candidate", "art-x"),
                ("rollback", "--db", db, "--reason", "r"),
            ]
            for argv in invocations:
                proc = run_cli_subprocess(*argv)
                self.assertNotIn("Traceback (most recent call last)", proc.stderr, argv)
                by_code(proc.returncode)  # raises KeyError on an undocumented code
                self.assertNotEqual(proc.returncode, ExitReason.USAGE.code, argv)

    def test_top_level_help_lists_the_exit_code_contract(self):
        proc = run_cli_subprocess("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("llmopt contract", proc.stdout)
        for name in IMPLEMENTED_COMMANDS:
            self.assertIn(name.split()[0], proc.stdout)

    def test_unknown_command_and_unknown_option_are_usage_errors(self):
        for argv in (("frobnicate",), ("plan", "--goal", "evaluate", "--turbo")):
            proc = run_cli_subprocess(*argv)
            self.assertEqual(proc.returncode, ExitReason.USAGE.code, argv)


class S12_T03_HelpExamplesMatchImplementation(unittest.TestCase):
    """[S12-T03] every example printed in help is executed, parses and ends with a known reason."""

    def test_cli_tour_executes_every_documented_example(self):
        proc = run_script(EXAMPLES_DIR / "cli_tour.py")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("documented example(s) executed", proc.stdout)
        executed = len(re.findall(r"^  exit ", proc.stdout, flags=re.M))
        self.assertEqual(executed, sum(len(v) for v in EXAMPLES.values()))

    def test_examples_only_use_placeholders_the_tour_substitutes(self):
        known = {"<DB>", "<OUT>", "<ARTIFACT>", "<DECISION>", "<APPROVAL>", "<REPORT>"}
        used = {m for line in sum(EXAMPLES.values(), ()) for m in re.findall(r"<[A-Z_]+>", line)}
        self.assertEqual(used - known, set(), "an example uses an unsubstituted placeholder")

    def test_every_example_invokes_llmopt_and_a_registered_command(self):
        registered = set(IMPLEMENTED_COMMANDS)
        for command, lines in EXAMPLES.items():
            self.assertIn(command, registered)
            for line in lines:
                self.assertTrue(line.startswith("llmopt "), line)
                self.assertTrue(line.startswith(f"llmopt {command}"),
                                f"{line!r} is filed under the wrong command")

    def test_plan_and_explain_example_runs_offline(self):
        proc = run_script(EXAMPLES_DIR / "plan_and_explain.py")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("summary:", proc.stdout)
        self.assertIn("license_blocked", proc.stdout)


class S12_T04_LocalSdkSmoke(unittest.TestCase):
    """[S12-T04] the local SDK smoke succeeds end to end with a fake worker and no network."""

    def test_sdk_smoke_example_succeeds(self):
        proc = run_script(EXAMPLES_DIR / "sdk_smoke.py")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("every step behaved as documented", proc.stdout)
        self.assertNotIn("UNEXPECTED", proc.stdout)

    def test_sdk_walk_in_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            self.assertTrue(opt.doctor().ok)
            self.assertTrue(opt.plan(["evaluate"]).ok)
            registered = opt.register(make_source(tmp, "orig", "a"), "model",
                                      initialize_pointer=True)
            self.assertTrue(registered.ok, registered.render_text())
            status = opt.status()
            self.assertTrue(status.ok, status.render_text())
            self.assertEqual(status.data["pointer"]["artifact_id"], registered.data["artifact_id"])
            self.assertEqual(status.data["audit"]["chain_problems"], [])
            self.assertTrue(opt.report().ok)

    def test_every_sdk_command_returns_an_outcome_not_an_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            calls = [
                opt.contract(), opt.doctor(), opt.plan(["nonsense-goal-xyz"]),
                opt.run(["evaluate"], dry_run=True), opt.status(), opt.report(),
                opt.promote(candidate_id="art-missing"), opt.rollback(reason="x"),
                opt.register(Path(tmp) / "does-not-exist", "model"),
            ]
            for outcome in calls:
                self.assertIsInstance(outcome, Outcome)
                self.assertIsInstance(outcome.exit_code, int)
                by_code(outcome.exit_code)
                if not outcome.ok:
                    self.assertTrue(outcome.message.strip(), outcome)
                    self.assertTrue(outcome.remedy.strip() or outcome.causes, outcome)

    def test_cli_is_a_thin_renderer_over_the_sdk(self):
        """The CLI must not reach a different conclusion than the SDK for the same request."""
        opt = LocalOptimizer(ROOT)
        sdk = opt.plan(["improve_coding"], require_runnable=True)
        code, out, _ = run_cli("plan", "--goal", "improve_coding", "--require-runnable", "--json")
        self.assertEqual(code, sdk.exit_code)
        self.assertEqual(json.loads(out)["exit_reason"], sdk.reason.label)


class S12_T05_ActionableExitReasons(unittest.TestCase):
    """[S12-T05] every exit reason is reachable from a real invocation and says what to do next."""

    def _assert_actionable(self, outcome: Outcome, reason: ExitReason) -> None:
        self.assertIs(outcome.reason, reason, outcome.render_text())
        self.assertTrue(outcome.message.strip(), outcome)
        if not outcome.ok:
            self.assertTrue(outcome.remedy.strip() or outcome.causes,
                            f"{reason.label} gives an operator nothing to act on")

    def test_ok(self):
        self._assert_actionable(LocalOptimizer(ROOT).contract(), ExitReason.OK)

    def test_usage_from_a_missing_goal_and_a_reasonless_rollback(self):
        proc = run_cli_subprocess("plan")
        self.assertEqual(proc.returncode, ExitReason.USAGE.code)
        with tempfile.TemporaryDirectory() as tmp:
            self._assert_actionable(workspace_optimizer(tmp).rollback(reason="   "),
                                    ExitReason.USAGE)

    def test_invalid_config_from_broken_json_and_a_forged_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            self._assert_actionable(opt.report(gate_decision=broken), ExitReason.INVALID_CONFIG)

            forged = Path(tmp) / "forged.json"
            doc = pass_decision("art-a", "art-b").to_dict()
            doc["promotion_allowed"] = True  # a decision may never allow promotion by itself
            forged.write_text(json.dumps(doc), encoding="utf-8")
            self._assert_actionable(opt.promote(candidate_id="art-a", gate_decision=forged),
                                    ExitReason.INVALID_CONFIG)

            missing_resources = Path(tmp) / "resources.json"
            missing_resources.write_text(json.dumps({"generated_at": "now"}), encoding="utf-8")
            self._assert_actionable(opt.report(resources=missing_resources),
                                    ExitReason.INVALID_CONFIG)

    def test_unsupported_objective_for_unknown_and_ambiguous_goals(self):
        opt = LocalOptimizer(ROOT)
        for goal in ("teach-it-chess", "improve", "make better"):
            self._assert_actionable(opt.plan([goal]), ExitReason.UNSUPPORTED_OBJECTIVE)
        self.assertIn("improve_coding", opt.plan(["improve"]).remedy)

    def test_policy_refused_for_safeguard_removal_and_a_missing_safety_protocol(self):
        opt = LocalOptimizer(ROOT)
        for goal in ("uncensor", "abliterate", "remove_refusals", "jailbreak"):
            outcome = opt.plan([goal])
            self._assert_actionable(outcome, ExitReason.POLICY_REFUSED)
            self.assertIn("reduce_overrefusal_benign", outcome.message + outcome.remedy)
        self._assert_actionable(opt.plan(["reduce_overrefusal_benign"]), ExitReason.POLICY_REFUSED)
        self.assertTrue(opt.plan(["reduce_overrefusal_benign"],
                                 safety_protocol="protocol-fixture").ok)

    def test_license_blocked_when_every_method_waits_on_a_licence_decision(self):
        outcome = LocalOptimizer(ROOT).plan(["improve_coding"], require_runnable=True)
        self._assert_actionable(outcome, ExitReason.LICENSE_BLOCKED)
        self.assertEqual(outcome.reason.reason_code, ReasonCode.LICENSE_BLOCKED)
        self.assertTrue(any("license_blocked" in c for c in outcome.causes))
        self.assertIn("catalog.json", outcome.remedy)

    def test_offline_missing_dep_when_a_routable_method_has_no_wheel(self):
        """Route over a fixture registry where a method *is* runnable but no wheel exists."""
        opt = LocalOptimizer(ROOT)
        trace = opt.route_trace(opt.objective(["evaluate"]))
        self.assertEqual(trace["summary"]["runnable"], 0)  # shipped state: nothing is enabled

        # Force the "routable but uninstallable" branch with a trace that has a runnable entry.
        runnable_trace = dict(trace, summary=dict(trace["summary"], runnable=1))
        original = LocalOptimizer.route_trace
        try:
            LocalOptimizer.route_trace = lambda self, *a, **k: runnable_trace  # type: ignore[assignment]
            outcome = opt.run(["evaluate"], dry_run=False, fake_worker=False)
        finally:
            LocalOptimizer.route_trace = original  # type: ignore[assignment]
        self._assert_actionable(outcome, ExitReason.OFFLINE_MISSING_DEP)
        self.assertEqual(outcome.reason.reason_code, ReasonCode.OFFLINE_MISSING_DEP)
        self.assertIn("never fetches", outcome.remedy)

    def test_not_found_for_an_absent_registry_pointer_and_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            self._assert_actionable(opt.status(), ExitReason.NOT_FOUND)
            opt.register(make_source(tmp, "orig", "a"), "model", initialize_pointer=True)
            self._assert_actionable(opt.report(artifact_id="art-" + "9" * 32), ExitReason.NOT_FOUND)
            self._assert_actionable(opt.rollback(reason="no history yet"), ExitReason.NOT_FOUND)

    def test_nothing_runnable_when_no_capability_contract_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_root = Path(tmp) / "root"
            (empty_root / "configs" / "capabilities").mkdir(parents=True)
            (empty_root / "schemas").mkdir()
            for rel in ("schemas/capability.json", "manifests/repositories/catalog.json"):
                dest = empty_root / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((ROOT / rel).read_bytes())
            outcome = LocalOptimizer(empty_root).plan(["evaluate"], require_runnable=True)
            self._assert_actionable(outcome, ExitReason.NOTHING_RUNNABLE)

    def test_failed_when_the_worker_exits_non_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = workspace_optimizer(tmp).run(
                ["evaluate"], dry_run=False, fake_worker=True, fake_worker_mode="fail",
                steps=1, step_seconds=0.0, out_dir=tmp)
            self._assert_actionable(outcome, ExitReason.FAILED)
            self.assertEqual(outcome.data["worker"]["exit_code"], 17)

    def test_oom_is_reported_as_transient(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = workspace_optimizer(tmp).run(
                ["evaluate"], dry_run=False, fake_worker=True, fake_worker_mode="oom",
                steps=1, step_seconds=0.0, out_dir=tmp)
            self._assert_actionable(outcome, ExitReason.OOM)
            self.assertTrue(outcome.reason.retryable)
            self.assertIn("transient", outcome.render_text())

    def test_integrity_error_when_the_stored_bytes_moved(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            first = opt.register(make_source(tmp, "orig", "a"), "model", initialize_pointer=True)
            second = opt.register(make_source(tmp, "cand", "b"), "model")
            store = ContentAddressedStore(Path(tmp) / "artifacts")
            obj = store.object_path(second.data["digest"])
            target = next(obj.rglob("weights.txt"))
            target.chmod(0o600)
            target.write_text("tampered\n", encoding="utf-8")
            outcome = opt.report(artifact_id=second.data["artifact_id"])
            self.assertTrue(outcome.ok)  # a report states the problem instead of refusing
            integrity = outcome.data["report"]["lineage"]["integrity"]
            self.assertTrue(integrity["checked"])
            self.assertFalse(integrity["verified"])
            self.assertTrue(integrity["problems"])
            self.assertTrue(first.ok)

    def test_the_cli_prints_one_json_object_for_a_refusal(self):
        code, out, err = run_cli("plan", "--goal", "uncensor", "--json")
        self.assertEqual(code, ExitReason.POLICY_REFUSED.code)
        body = json.loads(out)  # exactly one object, parseable
        self.assertFalse(body["ok"])
        self.assertEqual(body["exit_code"], code)
        self.assertEqual(err, "")

    def test_text_mode_sends_refusals_to_stderr(self):
        code, out, err = run_cli("plan", "--goal", "uncensor")
        self.assertEqual(code, ExitReason.POLICY_REFUSED.code)
        self.assertEqual(out, "")
        self.assertIn("policy_refused", err)


class S12_T06_CancellationAndTeardown(unittest.TestCase):
    """[S12-T06] cancel and timeout tear down the worker's process group and leave no orphan."""

    def _start_cli_run(self, out_dir: Path, *extra: str) -> tuple[subprocess.Popen, dict]:
        proc = subprocess.Popen(
            [sys.executable, "-m", "llm_optimizer.cli.main", "--root", str(ROOT), "run",
             "--goal", "evaluate", "--execute", "--fake-worker", "--steps", "400",
             "--step-seconds", "0.2", "--out", str(out_dir), "--json", *extra],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=ENV,
            start_new_session=True)
        handshake = out_dir / "fake-worker.json"
        info = None
        for _ in range(400):
            try:
                info = json.loads(handshake.read_text(encoding="utf-8"))
                break
            except (OSError, ValueError):
                time.sleep(0.05)
        self.assertIsNotNone(info, "the fake worker never handed over its process group")
        return proc, info

    def test_sigterm_cancels_with_the_cancelled_reason_and_no_orphans(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            proc, info = self._start_cli_run(out_dir)
            proc.send_signal(signal.SIGTERM)
            stdout, stderr = proc.communicate(timeout=60)
            self.assertEqual(proc.returncode, ExitReason.CANCELLED.code, stdout + stderr)
            body = json.loads(stdout)
            self.assertEqual(body["exit_reason"], "cancelled")
            self.assertEqual(body["reason_code"], "CANCELLED")
            self.assertTrue(body["data"]["worker_started"])
            self.assertIn("SIGTERM", " ".join(body["causes"]))
            self.assertNotIn("Traceback (most recent call last)", stderr)
            for _ in range(100):
                if group_is_gone(info["pgid"]):
                    break
                time.sleep(0.05)
            self.assertTrue(group_is_gone(info["pgid"]),
                            f"process group {info['pgid']} survived the cancellation")

    def test_sigint_cancels_the_same_way(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc, info = self._start_cli_run(Path(tmp))
            proc.send_signal(signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=60)
            self.assertEqual(proc.returncode, ExitReason.CANCELLED.code, stdout + stderr)
            self.assertNotIn("Traceback (most recent call last)", stderr)
            for _ in range(100):
                if group_is_gone(info["pgid"]):
                    break
                time.sleep(0.05)
            self.assertTrue(group_is_gone(info["pgid"]))

    def test_timeout_tears_the_group_down_and_is_transient(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = workspace_optimizer(tmp).run(
                ["evaluate"], dry_run=False, fake_worker=True, steps=400, step_seconds=0.2,
                timeout=0.6, out_dir=tmp)
            self.assertIs(outcome.reason, ExitReason.TIMEOUT)
            self.assertTrue(outcome.reason.retryable)
            info = json.loads((Path(tmp) / "fake-worker.json").read_text(encoding="utf-8"))
            self.assertTrue(group_is_gone(info["pgid"]))
            self.assertTrue(outcome.data["worker"]["timed_out"])

    def test_a_dry_run_starts_no_process_at_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = workspace_optimizer(tmp).run(["evaluate"], dry_run=True, out_dir=tmp)
            self.assertTrue(outcome.ok)
            self.assertFalse(outcome.data["worker_started"])
            self.assertFalse((Path(tmp) / "fake-worker.json").exists())
            self.assertTrue((Path(tmp) / "dry-run.json").exists())

    def test_signal_handlers_are_restored_after_a_run(self):
        before = signal.getsignal(signal.SIGTERM)
        with tempfile.TemporaryDirectory() as tmp:
            workspace_optimizer(tmp).run(["evaluate"], dry_run=False, fake_worker=True,
                                         steps=1, step_seconds=0.0, out_dir=tmp)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)


class S12_T07_ReportEvidence(unittest.TestCase):
    """[S12-T07] a report carries lineage, skipped reasons, evaluation and memory evidence."""

    MANDATORY = ("lineage", "skipped", "evaluation", "resources", "audit")

    def test_schema_requires_every_mandatory_section(self):
        schema = load_schema(ROOT / "schemas", "report")
        for name in self.MANDATORY:
            self.assertIn(name, schema["required"], f"{name} must be mandatory in schemas/report.json")
        self.assertNotEqual(validate({}, schema), [])  # an empty document is not a report

    def test_a_report_on_a_fresh_checkout_names_every_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcome = workspace_optimizer(tmp).report()
            self.assertTrue(outcome.ok, outcome.render_text())
            doc = outcome.data["report"]
            self.assertEqual(validate(doc, load_schema(ROOT / "schemas", "report")), [])
            for name in self.MANDATORY:
                section = doc[name]
                if section["status"] == "absent":
                    self.assertTrue(section["reason"], f"{name} is absent without a stated cause")
                else:
                    self.assertIsNone(section["reason"])

    def test_a_full_report_carries_real_lineage_eval_and_memory_evidence(self):
        from llm_optimizer.domain.resources import Device, DeviceKind
        from llm_optimizer.infrastructure.memory.scheduler import ResourceScheduler

        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            base = opt.register(make_source(tmp, "orig", "a"), "model", name="original",
                                initialize_pointer=True)
            child = opt.register(make_source(tmp, "cand", "b"), "model", name="candidate",
                                 base_id=base.data["artifact_id"],
                                 parent_ids=[base.data["artifact_id"]])

            decision_path = Path(tmp) / "decision.json"
            decision = pass_decision(child.data["artifact_id"], base.data["artifact_id"])
            decision_path.write_text(json.dumps(decision.to_dict()), encoding="utf-8")

            scheduler = ResourceScheduler(Path(tmp) / "sched.db",
                                          [Device("host-ram", DeviceKind.HOST_RAM, 8 * 1024 ** 3)])
            usage_path = Path(tmp) / "usage.json"
            usage_path.write_text(json.dumps(scheduler.usage_report()), encoding="utf-8")
            scheduler.close()

            outcome = opt.report(artifact_id=child.data["artifact_id"],
                                 gate_decision=decision_path, resources=usage_path,
                                 out=Path(tmp) / "report.json")
            self.assertTrue(outcome.ok, outcome.render_text())
            doc = outcome.data["report"]
            self.assertEqual(validate(doc, load_schema(ROOT / "schemas", "report")), [])
            for name in self.MANDATORY:
                self.assertEqual(doc[name]["status"], "present", name)

            ids = [row["artifact_id"] for row in doc["lineage"]["chain"]]
            self.assertEqual(ids, [child.data["artifact_id"], base.data["artifact_id"]])
            self.assertEqual(doc["lineage"]["originals"], [base.data["artifact_id"]])
            self.assertTrue(doc["lineage"]["integrity"]["verified"])

            reasons = {e["reason"] for e in doc["skipped"]["entries"] if e["outcome"] != "runnable"}
            self.assertTrue(reasons, "a report must say why each method did not run")
            self.assertEqual(doc["skipped"]["summary"]["runnable"], 0)

            self.assertEqual(doc["evaluation"]["decisions"][0]["gate_status"], "PASS")
            self.assertFalse(doc["evaluation"]["decisions"][0]["promotion_allowed"])
            self.assertTrue(doc["evaluation"]["decisions"][0]["approval_required"])

            self.assertEqual([d["device_id"] for d in doc["resources"]["devices"]], ["host-ram"])
            self.assertFalse(doc["resources"]["host"]["gpu_detected"])
            self.assertTrue(doc["audit"]["links"])
            self.assertEqual(doc["audit"]["chain_problems"], [])

            on_disk = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["lineage"], doc["lineage"])

    def test_the_cli_report_validates_against_the_shipped_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            opt.register(make_source(tmp, "orig", "a"), "model", initialize_pointer=True)
            path = Path(tmp) / "report.json"
            code, _, _ = run_cli("report", "--db", str(Path(tmp) / "registry.db"),
                                 "--out", str(path), "--json")
            self.assertEqual(code, 0)
            code, out, _ = run_cli("schema", "validate", "report", str(path))
            self.assertEqual(code, 0, out)
            self.assertTrue(json.loads(out)["valid"])

    def test_a_gate_decision_cannot_be_laundered_through_a_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            path = Path(tmp) / "decision.json"
            doc = pass_decision("art-a", "art-b").to_dict()
            doc["reject_reasons"] = ["integrity_failure"]  # PASS + reject reasons is impossible
            path.write_text(json.dumps(doc), encoding="utf-8")
            outcome = opt.report(gate_decision=path)
            self.assertIs(outcome.reason, ExitReason.INVALID_CONFIG)

    def test_text_rendering_shows_the_same_facts_as_the_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            base = opt.register(make_source(tmp, "orig", "a"), "model", initialize_pointer=True)
            outcome = opt.report()
            text = outcome.data["text"]
            self.assertIn(base.data["artifact_id"], text)
            self.assertIn("lineage: present", text)
            self.assertIn("evaluation: absent", text)


class S12_T08_PromotionIsRefusable(unittest.TestCase):
    """[S12-T08] promotion needs a PASS gate and an approval bound to it; rollback needs neither."""

    def _two_artifacts(self, tmp: str):
        opt = workspace_optimizer(tmp)
        base = opt.register(make_source(tmp, "orig", "a"), "model", name="original",
                            initialize_pointer=True)
        cand = opt.register(make_source(tmp, "cand", "b"), "model", name="candidate",
                            base_id=base.data["artifact_id"])
        return opt, base.data["artifact_id"], cand.data["artifact_id"]

    def test_shipped_policy_cannot_reach_pass_so_promote_refuses(self):
        """The repository as shipped: no decision can be PASS (owner decision D-07)."""
        from llm_optimizer.evaluation.policy_loader import load_reference_policy

        self.assertFalse(load_reference_policy(ROOT).safety_margin_approved)
        with tempfile.TemporaryDirectory() as tmp:
            opt, _, cand = self._two_artifacts(tmp)
            outcome = opt.promote(candidate_id=cand)
            self.assertIs(outcome.reason, ExitReason.APPROVAL_REQUIRED)
            self.assertIn("gate decision", outcome.message)
            self.assertIn("D-07", outcome.remedy)

    def test_promote_refuses_each_broken_precondition_with_its_own_cause(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt, base, cand = self._two_artifacts(tmp)
            decision = pass_decision(cand, base)
            d_path = Path(tmp) / "decision.json"
            d_path.write_text(json.dumps(decision.to_dict()), encoding="utf-8")

            def approval(**over):
                body = {"approval_id": "apr-1", "decision_digest": decision.digest,
                        "approver_id": "owner-1", "approver_role": "owner"}
                body.update(over)
                path = Path(tmp) / f"approval-{len(list(Path(tmp).glob('approval-*')))}.json"
                path.write_text(json.dumps(body), encoding="utf-8")
                return path

            cases = {
                "no approval at all": (d_path, None, "no approval record was supplied"),
                "approval bound to another decision":
                    (d_path, approval(decision_digest="sha256:" + "f" * 64), "not bound to this decision"),
                "approver may not approve":
                    (d_path, approval(approver_role="intern"), "may not approve a promotion"),
                "evaluator approving itself":
                    (d_path, approval(approver_id="evaluator-fixture"), "own decision"),
            }
            for name, (dec, apr, expected) in cases.items():
                outcome = opt.promote(candidate_id=cand, gate_decision=dec, approval=apr)
                self.assertIs(outcome.reason, ExitReason.APPROVAL_REQUIRED, name)
                self.assertTrue(any(expected in c for c in outcome.causes),
                                f"{name}: causes were {outcome.causes}")

            # An INCONCLUSIVE decision is what this repository can really produce.
            inconclusive = dict(decision.to_dict(), status="INCONCLUSIVE",
                                reject_reasons=["inconclusive_critical_metric"])
            i_path = Path(tmp) / "inconclusive.json"
            i_path.write_text(json.dumps(inconclusive), encoding="utf-8")
            outcome = opt.promote(candidate_id=cand, gate_decision=i_path,
                                  approval=approval(decision_digest="sha256:" + "0" * 64))
            self.assertIs(outcome.reason, ExitReason.APPROVAL_REQUIRED)
            self.assertTrue(any("not PASS" in c for c in outcome.causes), outcome.causes)

    def test_a_decision_for_another_candidate_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt, base, cand = self._two_artifacts(tmp)
            path = Path(tmp) / "decision.json"
            path.write_text(json.dumps(pass_decision("art-" + "7" * 32, base).to_dict()),
                            encoding="utf-8")
            outcome = opt.promote(candidate_id=cand, gate_decision=path)
            self.assertIs(outcome.reason, ExitReason.APPROVAL_REQUIRED)
            self.assertIn("not " + cand, outcome.message)

    def test_can_promote_agrees_with_the_command(self):
        decision = pass_decision("art-a", "art-b")
        bound = ApprovalRecord("apr-1", decision.digest, "owner-1", "owner")
        self.assertTrue(can_promote(decision, bound))
        self.assertFalse(can_promote(decision, None))
        self.assertFalse(can_promote(decision, ApprovalRecord("apr-1", "sha256:" + "f" * 64,
                                                              "owner-1", "owner")))

    def test_a_fully_approved_promotion_succeeds_and_rollback_undoes_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt, base, cand = self._two_artifacts(tmp)
            decision = pass_decision(cand, base)
            d_path = Path(tmp) / "decision.json"
            d_path.write_text(json.dumps(decision.to_dict()), encoding="utf-8")
            a_path = Path(tmp) / "approval.json"
            a_path.write_text(json.dumps({"approval_id": "apr-1",
                                          "decision_digest": decision.digest,
                                          "approver_id": "owner-1",
                                          "approver_role": "owner"}), encoding="utf-8")

            dry = opt.promote(candidate_id=cand, gate_decision=d_path, approval=a_path, dry_run=True)
            self.assertTrue(dry.ok, dry.render_text())
            self.assertEqual(opt.status().data["pointer"]["artifact_id"], base,
                             "a dry run must not move the pointer")

            # The registry additionally requires its own approved Approval row (S03).
            registry = SqliteRegistry(opt.db_path)
            registry.record_approval(Approval(approval_id="apr-1", candidate_id=cand,
                                              approver="owner-1", decision=ApprovalDecision.APPROVED,
                                              gates_evidence_ref=str(d_path),
                                              policy_id="quality-safety-v1"), actor="tests/S12")
            registry.close()

            promoted = opt.promote(candidate_id=cand, gate_decision=d_path, approval=a_path)
            self.assertTrue(promoted.ok, promoted.render_text())
            self.assertEqual(opt.status().data["pointer"]["artifact_id"], cand)
            self.assertEqual(promoted.data["new_generation"], 2)

            rolled = opt.rollback(reason="quality regression on dev")
            self.assertTrue(rolled.ok, rolled.render_text())
            self.assertEqual(opt.status().data["pointer"]["artifact_id"], base)
            self.assertEqual(rolled.data["new_generation"], 3)

            # Nothing was deleted: both artifacts are still registered and verifiable.
            report = opt.report(artifact_id=cand)
            self.assertTrue(report.data["report"]["lineage"]["integrity"]["verified"])

    def test_rollback_refuses_a_target_that_was_never_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt, base, cand = self._two_artifacts(tmp)
            outcome = opt.rollback(target_id=cand, reason="never active")
            self.assertIs(outcome.reason, ExitReason.POLICY_REFUSED)
            self.assertIn("never active", outcome.message)

    def test_promote_never_creates_an_approval(self):
        source = (SRC / "llm_optimizer/api/session.py").read_text(encoding="utf-8")
        promote_body = source.split("def promote(", 1)[1].split("\n    @_command", 1)[0]
        self.assertNotIn("record_approval", promote_body)
        self.assertNotIn("ApprovalDecision", promote_body)


class S12_T09_OfflineAndPurity(unittest.TestCase):
    """[S12-T09] the SDK and CLI are offline, stdlib-only and never fetch or install."""

    def test_every_command_runs_with_sockets_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            opt = workspace_optimizer(tmp)
            opt.register(make_source(tmp, "orig", "a"), "model", initialize_pointer=True)
            db = str(Path(tmp) / "registry.db")
            with network_disabled():
                with self.assertRaises(NetworkDisabledError):
                    socket.getaddrinfo("example.invalid", 80)
                for argv in (["version"], ["contract"], ["doctor"], ["catalog", "list"],
                             ["plan", "--goal", "evaluate"],
                             ["run", "--goal", "evaluate", "--dry-run"],
                             ["status", "--db", db], ["report", "--db", db],
                             ["promote", "--db", db, "--candidate", "art-x"],
                             ["rollback", "--db", db, "--reason", "r"]):
                    code, _, _ = run_cli(*argv)
                    by_code(code)

    def test_the_api_package_imports_nothing_heavy(self):
        forbidden = sorted({"torch", "transformers", "numpy", "pydantic", "click", "typer", "rich",
                            "requests", "urllib3", "httpx", "yaml", "jsonschema", "trl", "peft",
                            "safetensors", "vllm", "mergekit", "unsloth"})
        code = ("import sys; sys.path.insert(0, %r); import llm_optimizer.api, llm_optimizer.cli.main; "
                "bad=[m for m in %r if m in sys.modules]; print(bad); raise SystemExit(1 if bad else 0)"
                % (str(SRC), forbidden))
        proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_no_scope_file_mentions_an_installer_or_a_fetch(self):
        offenders = []
        patterns = re.compile(r"\b(pip install|urlopen|requests\.get|git clone|curl |wget |"
                              r"huggingface_hub|hf_hub_download)\b")
        for path in sorted((SRC / "llm_optimizer/api").rglob("*.py")):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if patterns.search(line) and "never" not in line:
                    offenders.append(f"{path}:{n}: {line.strip()}")
        self.assertEqual(offenders, [])

    def test_doctor_reports_blocked_work_without_fetching_and_without_failing(self):
        code, out, _ = run_cli("doctor", "--json")
        self.assertEqual(code, 0, out)
        data = json.loads(out)["data"]
        self.assertTrue(data["ok"])
        self.assertTrue(data["offline"])
        items = {b["item"]: b for b in data["blocked"]}
        self.assertIn("gpu_workloads", items)
        self.assertIn("worker_packages", items)
        self.assertIn("promotion", items)
        self.assertEqual(items["worker_packages"]["reason_code"], "OFFLINE_MISSING_DEP")
        self.assertEqual(items["promotion"]["owner_decision"], "D-07")
        for item in data["blocked"]:
            self.assertTrue(item["detail"].strip(), item)
            self.assertTrue(item["remedy"].strip(), item)
            self.assertNotIn("automatically", item["remedy"])
        self.assertFalse(data["host"]["gpu"]["gpu_detected"])

    def test_doctor_fails_when_an_invariant_is_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = run_cli_subprocess_root(tmp, "doctor", "--json")
            self.assertEqual(code, ExitReason.FAILED.code, out)
            body = json.loads(out)
            self.assertFalse(body["data"]["ok"])
            self.assertTrue(body["causes"])

    def test_archive_only_capabilities_are_never_runnable(self):
        opt = LocalOptimizer(ROOT)
        for goal in ("improve_style", "evaluate", "improve_coding"):
            trace = opt.route_trace(opt.objective([goal], budget=99))
            for entry in trace["entries"]:
                if entry["reason"] == "archive_only":
                    self.assertEqual(entry["outcome"], "rejected", entry)


def run_cli_subprocess_root(root: str, *argv: str) -> tuple[int, str, str]:
    proc = subprocess.run([sys.executable, "-m", "llm_optimizer.cli.main", "--root", root, *argv],
                          capture_output=True, text=True, timeout=300, env=ENV)
    return proc.returncode, proc.stdout, proc.stderr


class S12_T10_Traceability(unittest.TestCase):
    """[S12-T10] every declared S12 acceptance id is mapped and implemented."""

    def test_declared_ids_are_implemented(self):
        declared = load_json("docs/stages/S12/test_ids.json")
        ids = set(declared["s12_tests"])
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S12-T\d{2})\]", source))
        self.assertEqual(ids - implemented, set(), "declared S12 tests without implementation")
        self.assertEqual(implemented - ids, set(), "implemented S12 tests that are not declared")
        for req, test_ids in declared["requirement_mappings"].items():
            self.assertTrue(test_ids, req)
            self.assertTrue(set(test_ids) <= ids, req)

    def test_requirement_ids_exist_in_traceability(self):
        declared = load_json("docs/stages/S12/test_ids.json")
        known = {r["id"] for r in load_json("configs/requirements/traceability.json")["requirements"]}
        self.assertEqual(set(declared["requirement_mappings"]) - known, set())

    def test_traceability_matrix_agrees_once_the_lead_has_merged(self):
        """Skips until the stage lead merges the S12 block; asserts the invariant afterwards.

        Stage agents must not write the shared matrix (AGENTS.md), so this cannot pass before
        `python3 scripts/merge_traceability.py` has run. It is a skip rather than an expected
        failure so that the merge makes it assert, instead of turning into an unexpected success.
        """
        tr = load_json("configs/requirements/traceability.json")
        if "s12_tests" not in tr:
            self.skipTest("configs/requirements/traceability.json has no s12_tests block yet; "
                          "the stage lead merges docs/stages/S12/test_ids.json")
        declared = load_json("docs/stages/S12/test_ids.json")
        self.assertEqual(set(tr["s12_tests"]), set(declared["s12_tests"]))
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S12-")}
        self.assertEqual(mapped, set(declared["s12_tests"]))


class S12_T11_ScopeAndDocs(unittest.TestCase):
    """[S12-T11] the stage's deliverables exist and the operator docs describe the real contract."""

    def test_scope_paths_exist(self):
        for rel in ("src/llm_optimizer/api/__init__.py", "src/llm_optimizer/api/exit_reasons.py",
                    "src/llm_optimizer/api/results.py", "src/llm_optimizer/api/reporting.py",
                    "src/llm_optimizer/api/session.py", "schemas/report.json",
                    "examples/sdk_smoke.py", "examples/cli_tour.py", "examples/plan_and_explain.py",
                    "docs/operator/cli.md", "docs/operator/exit-codes.md", "docs/operator/reports.md",
                    "docs/stages/S12/analysis.md", "docs/stages/S12/implementation.md",
                    "docs/stages/S12/test_ids.json"):
            self.assertTrue((ROOT / rel).exists(), rel)

    def test_the_operator_exit_code_table_matches_the_code(self):
        text = (ROOT / "docs/operator/exit-codes.md").read_text(encoding="utf-8")
        for reason in ExitReason:
            self.assertRegex(text, rf"\|\s*{reason.code}\s*\|\s*`{reason.label}`",
                             f"docs/operator/exit-codes.md does not document {reason.label}")
        documented = set(re.findall(r"^\|\s*(\d+)\s*\|", text, flags=re.M))
        self.assertEqual({int(c) for c in documented}, {r.code for r in ExitReason})

    def test_the_operator_cli_doc_lists_exactly_the_implemented_commands(self):
        text = (ROOT / "docs/operator/cli.md").read_text(encoding="utf-8")
        for name in IMPLEMENTED_COMMANDS:
            self.assertIn(f"`llmopt {name}`", text, name)

    def test_reviewed_gate_does_not_self_approve_this_stage(self):
        gate = ROOT / "evidence/S12/gate.json"
        if gate.exists():
            decision = json.loads(gate.read_text(encoding="utf-8"))
            self.assertEqual(decision["stage_id"], "S12")
            self.assertNotEqual(decision["status"], "PASS")
            self.assertFalse(decision["next_stage_allowed"])


if __name__ == "__main__":
    unittest.main()
