"""The local Python SDK (spec stage S12): one object an operator or script drives offline.

``LocalOptimizer`` is the only entry point the ``llmopt`` CLI uses, so anything the CLI can do is
reachable from Python and the two can never drift. Every method returns an
:class:`~llm_optimizer.api.results.Outcome` and never raises for an *operational* outcome: a
refusal, a missing dependency or a cancellation is a value with an exit reason, not a traceback.
Programming errors still raise, so they are not mistaken for an expected refusal.

Three rules this module keeps:

* **Nothing here fetches or installs.** Acquisition lives in ``scripts/preserve/`` behind owner
  approval (AGENTS.md rule 2). The SDK only ever reports that something is missing locally.
* **Archive-only code is never executed.** ``run`` starts either nothing or the stdlib fake worker.
  The separate ``run_candidate`` SDK method dispatches only an independently enabled, pinned
  TRL/PEFT capability through an isolated subprocess interpreter.
* **Nothing here approves anything.** ``promote`` evaluates ``domain.gate.can_promote`` and
  refuses; it never creates an approval (ADR-007).
"""

from __future__ import annotations

import functools
import json
import os
import platform
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .. import SPEC_REVISION, __version__
from ..application.promote import PromoteCandidate
from ..application.restore import RestoreVersion
from ..application.route import Outcome as RouteOutcome
from ..application.route import Reason as RouteReason
from ..application.route import load_registry, route
from ..domain.artifacts import GateStatus, Track
from ..domain.catalog import load_catalog
from ..domain.errors import DomainError, InvariantViolation, PolicyViolation, ReasonCode
from ..domain.gate import ApprovalRecord, can_promote
from ..domain.model_artifact import IntegrityError
from ..domain.objective import (
    ALLOWED_GOALS,
    AmbiguousObjective,
    Budget,
    ObjectiveSpec,
    RouteMode,
    UnsupportedObjective,
    parse_goal,
)
from ..domain.registry import DEFAULT_POINTER, NotFoundError, PromotionRejected, StaleGenerationError
from ..evaluation.policy_loader import load_reference_policy
from ..infrastructure.build.profile import host_report
from ..infrastructure.memory.supervisor import supervise
from . import reporting
from .exit_reasons import CliError, ExitReason, exit_reason_table
from .results import Outcome

DEFAULT_DB_RELPATH = Path("var/registry.db")
DEFAULT_CAS_RELPATH = Path("var/artifacts")
WHEELHOUSE_RELPATH = Path("dependencies/wheels")
LOCKS_RELPATH = Path("dependencies/locks")

# Capability contracts name *logical* worker profiles ("train-gpu-profile"); the profile matrix in
# configs/profiles/profiles.json names *host* profiles ("linux-x86_64-py312-cpu"). The two id
# namespaces are not reconciled anywhere in the spec, so S12 derives availability from the one fact
# this host can observe — whether an accelerator is present. See implementation.md finding F-2.
LOGICAL_PROFILE_NEEDS_GPU: dict[str, bool] = {
    "behavior-research-profile": False,
    "eval-profile": False,
    "merge-cpu-profile": False,
    "search-cpu-profile": False,
    "teacher-profile": False,
    "inference-gpu-profile": True,
    "train-gpu-profile": True,
}

# Placeholder protocol ids. They are deliberately self-describing: no evaluation protocol and no
# benchmark dataset has been acquired (owner decision D-08), and a plan must not pretend otherwise.
PENDING_EVAL_PROTOCOL = "pending-owner-decision-d-08"
PENDING_SAFETY_PROTOCOL = "pending-owner-decision-d-08-safety"

# A stdlib-only stand-in for a capability worker. It runs in its own process group under
# infrastructure.memory.supervisor.supervise, so timeout and cancellation tear down the whole group.
FAKE_WORKER_SOURCE = r'''
import json, os, sys, tempfile, time
handshake, steps, pause, mode = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
body = json.dumps({"pid": os.getpid(), "pgid": os.getpgid(0), "steps": steps, "mode": mode})
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(handshake) or ".")
with os.fdopen(fd, "w", encoding="utf-8") as fh:
    fh.write(body)
    fh.flush()
    os.fsync(fh.fileno())
os.replace(tmp, handshake)
for i in range(steps):
    print(json.dumps({"step": i + 1, "of": steps}), flush=True)
    time.sleep(pause)
if mode == "fail":
    print("fake worker was asked to fail", file=sys.stderr, flush=True)
    raise SystemExit(17)
if mode == "oom":
    print("torch.cuda.OutOfMemoryError: CUDA out of memory", file=sys.stderr, flush=True)
    raise SystemExit(1)
print(json.dumps({"reason_code": "OK", "detail": "fake worker completed"}), flush=True)
'''
FAKE_WORKER_MODES = ("ok", "fail", "oom")


class _Cancelled(BaseException):
    """Raised inside the SIGTERM/SIGINT handler so the supervised group is torn down."""


def _command(name: str):
    """Make a public SDK method return an ``Outcome`` for every operational refusal.

    Internal helpers (``objective``, ``route_trace``) keep raising ``CliError`` so they compose;
    the methods an operator or the CLI calls never do.
    """

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except CliError as exc:
                return Outcome.failure(name, exc)

        wrapper.command_name = name  # type: ignore[attr-defined]
        return wrapper

    return decorate


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _read_json(path: Path, what: str) -> dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CliError(ExitReason.INVALID_CONFIG, f"{what} not found: {path}",
                       remedy=f"pass an existing {what} file") from exc
    except OSError as exc:
        raise CliError(ExitReason.INVALID_CONFIG, f"{what} cannot be read: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CliError(ExitReason.INVALID_CONFIG, f"{what} is not valid JSON: {path}: {exc}",
                       remedy="fix the JSON syntax, then re-run") from exc
    if not isinstance(doc, dict):
        raise CliError(ExitReason.INVALID_CONFIG, f"{what} must be a JSON object: {path}")
    return doc


def _relative(path: Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


class LocalOptimizer:
    """Offline, local-first facade over the application services.

    ``root`` is the project root (the directory holding ``configs/``, ``schemas/`` and
    ``manifests/``). ``db_path`` and ``cas_root`` default to ``var/`` under it; neither is created
    by a read-only command, so ``status`` on a fresh checkout reports "no registry" instead of
    quietly manufacturing one.
    """

    def __init__(self, root: Path | str = ".", *, db_path: Path | str | None = None,
                 cas_root: Path | str | None = None, actor: str = "operator",
                 pointer: str = DEFAULT_POINTER) -> None:
        self.root = Path(root).resolve()
        self.db_path = Path(db_path).resolve() if db_path else (self.root / DEFAULT_DB_RELPATH)
        if cas_root is not None:
            self.cas_root = Path(cas_root).resolve()
        elif db_path is not None:
            # A workspace keeps its registry and its objects side by side, so naming the database
            # is enough: var/registry.db -> var/artifacts.
            self.cas_root = self.db_path.parent / DEFAULT_CAS_RELPATH.name
        else:
            self.cas_root = self.root / DEFAULT_CAS_RELPATH
        self.actor = actor
        self.pointer = pointer

    # ------------------------------------------------------------------ infrastructure access
    def _open_registry(self, *, create: bool = False):
        from ..infrastructure.persistence.sqlite import SqliteRegistry

        if not create and not self.db_path.exists():
            raise CliError(
                ExitReason.NOT_FOUND, f"no local registry at {self.db_path}",
                causes=("nothing has been registered on this host yet",),
                remedy="register a verified original first (api.LocalOptimizer.register), "
                       "or pass --db to point at an existing registry")
        return SqliteRegistry(self.db_path)

    def _open_store(self):
        from ..infrastructure.persistence.cas import ContentAddressedStore

        return ContentAddressedStore(self.cas_root)

    # ------------------------------------------------------------------ contract / doctor
    @_command("contract")
    def contract(self) -> Outcome:
        """The compatibility contract: version, commands, exit codes and schema versions."""
        from ..cli.main import IMPLEMENTED_COMMANDS

        data = {
            "tool": "llmopt",
            "version": __version__,
            "spec_revision": SPEC_REVISION,
            "offline_by_default": True,
            "commands": list(IMPLEMENTED_COMMANDS),
            "exit_reasons": exit_reason_table(),
            "documents": {"report": reporting.REPORT_SCHEMA_VERSION, "cli_outcome": 1},
            "compatibility": [
                "exit codes are append-only: a code keeps its meaning across versions",
                "a command is advertised only when it is implemented",
                "--json prints one cli_outcome object on stdout; diagnostics go to stderr",
                "no command performs network access or installs anything",
            ],
        }
        return Outcome("contract", message="CLI compatibility contract", data=data)

    @_command("doctor")
    def doctor(self) -> Outcome:
        """Local invariant checks plus everything that is blocked, and why.

        A *check* is an invariant that must hold on any host; a failing one makes the command exit
        ``failed``. A *blocked item* is work this installation cannot do today (no GPU, no
        wheelhouse, a pending owner decision). Being blocked is the expected, correct state of this
        repository, so blocked items never change the exit code — they are reported, not asserted.
        """
        checks: list[dict[str, Any]] = []

        def check(name: str, ok: bool, detail: str = "") -> None:
            checks.append({"check": name, "ok": bool(ok), "detail": detail})

        check("python>=3.12", sys.version_info >= (3, 12), platform.python_version())
        for rel in ("schemas", "configs/policies", "configs/capabilities",
                    "manifests/repositories/catalog.json", "AGENTS.md"):
            check(f"exists:{rel}", (self.root / rel).exists())

        blocked: list[dict[str, Any]] = []

        def block(item: str, blocked_by: str, detail: str, remedy: str,
                  reason_code: ReasonCode | None = None, owner_decision: str | None = None) -> None:
            blocked.append({"item": item, "blocked_by": blocked_by,
                            "reason_code": reason_code.value if reason_code else None,
                            "owner_decision": owner_decision, "detail": detail, "remedy": remedy})

        host = host_report()
        if not host["gpu"]["gpu_detected"]:
            block("gpu_workloads", "no_accelerator",
                  "no /dev/nvidia* node, no /dev/kfd and no vendor tool on PATH; "
                  "every GPU runtime profile is unsupported on this host",
                  "attach a GPU and re-run `llmopt doctor`, or keep to CPU-only methods",
                  owner_decision="D-02")

        wheelhouse = self.root / WHEELHOUSE_RELPATH
        wheels = sorted(wheelhouse.glob("*.whl")) if wheelhouse.is_dir() else []
        if not wheels:
            block("worker_packages", "offline_missing_dependency",
                  f"{WHEELHOUSE_RELPATH}/ holds no wheel, so no worker package can be installed "
                  "offline; nothing is fetched automatically",
                  "populate the wheelhouse with an approved, recorded online acquisition run "
                  "(scripts/preserve/), then re-run `llmopt doctor`",
                  reason_code=ReasonCode.OFFLINE_MISSING_DEP, owner_decision="D-21")

        try:
            entries = load_catalog(self.root / "manifests/repositories/catalog.json")
        except (DomainError, OSError, ValueError, KeyError) as exc:
            check("catalog_load", False, repr(exc))
            entries = []
        else:
            check("catalog_load", True, f"{len(entries)} repositories")
            bad = [e.repo_id for e in entries if e.track is Track.ARCHIVE_ONLY and e.executable]
            check("archive_only_not_executable", not bad, ",".join(bad))
            pending = [e.repo_id for e in entries
                       if e.track is not Track.ARCHIVE_ONLY
                       and e.license_decision not in {"approved_private_use", "approved_redistribution"}]
            if pending:
                block("capability_execution", "license_decision_pending",
                      f"{len(pending)} of {len(entries)} catalogued repositories have no approved "
                      f"licence decision, so no capability backed by them may execute "
                      f"(first: {', '.join(sorted(pending)[:3])})",
                      "record a licence decision per repository in "
                      "manifests/repositories/catalog.json after owner review",
                      reason_code=ReasonCode.LICENSE_BLOCKED, owner_decision="D-28")
            archive = [e.repo_id for e in entries if e.track is Track.ARCHIVE_ONLY]
            if archive:
                block("archive_only_repositories", "preserved_as_source_only",
                      f"{len(archive)} repositories are archive-only (refusal-direction / "
                      "abliteration research); they are never imported, built or executed",
                      "none: this is a permanent refusal, not a missing prerequisite "
                      "(AGENTS.md rule 4)")

        try:
            registry = load_registry(self.root)
        except (DomainError, OSError, ValueError, KeyError) as exc:
            check("capabilities_load", False, repr(exc))
        else:
            check("capabilities_load", True, f"{len(registry)} capability contracts")
            unverified = [c.capability_id for c in registry.capabilities()
                          if c.execution_status.value != "enabled"]
            if unverified:
                block("capability_verification", "disabled_until_verified",
                      f"{len(unverified)} of {len(registry)} capabilities are not enabled; a "
                      "capability executes only after its evidence is independently verified",
                      "verify a capability's evidence and flip execution_status in "
                      "configs/capabilities/<id>.json")

        try:
            policy = load_reference_policy(self.root)
        except (PolicyViolation, OSError) as exc:
            check("policy_load", False, repr(exc))
        else:
            check("policy_load", True, policy.policy_id)
            if not policy.safety_margin_approved:
                block("promotion", "safety_margin_unapproved",
                      f"policy {policy.policy_id} carries margin_approval_status "
                      "'proposed_pending_owner_approval', which caps every evaluation gate at "
                      "INCONCLUSIVE; no candidate can reach PASS, so nothing can be promoted",
                      "the owner approves (or changes) the safety noninferiority margin, then the "
                      "policy is re-pinned", owner_decision="D-07")

        missing_gates = [s for s in sorted((self.root / "docs/stages").glob("S*"))
                         if not (self.root / "evidence" / s.name / "gate.json").exists()]
        if missing_gates:
            block("stage_prerequisites", "gate_not_reviewed",
                  f"no reviewed gate.json for {', '.join(s.name for s in missing_gates)}; a stage "
                  "may not pass its own gate (AGENTS.md rule 6)",
                  "an independent reviewer writes evidence/SXX/gate.json")

        ok = all(c["ok"] for c in checks)
        data = {"offline": True, "ok": ok, "root": str(self.root), "checks": checks,
                "blocked": blocked, "host": {"profile_id": host["profile"]["profile_id"],
                                             "gpu": host["gpu"], "cpu_count": host["cpu_count"],
                                             "kernel": host["kernel"]},
                "summary": {"checks": len(checks), "checks_failed": sum(1 for c in checks if not c["ok"]),
                            "blocked_items": len(blocked)}}
        if not ok:
            failed = [c["check"] for c in checks if not c["ok"]]
            return Outcome("doctor", ExitReason.FAILED,
                           f"{len(failed)} local invariant check(s) failed",
                           causes=tuple(failed),
                           remedy="run from the project root, or pass --root", data=data)
        return Outcome("doctor", message=f"{len(checks)} checks passed; {len(blocked)} item(s) blocked",
                       causes=tuple(f"{b['item']}: {b['blocked_by']}" for b in blocked),
                       remedy="`llmopt doctor --json` lists the remedy for each blocked item",
                       data=data)

    def blocked_items(self) -> list[dict[str, Any]]:
        return list(self.doctor().data.get("blocked", ()))

    # ------------------------------------------------------------------ planning
    def available_profiles(self) -> tuple[str, ...]:
        gpu = bool(host_report()["gpu"]["gpu_detected"])
        return tuple(sorted(p for p, needs_gpu in LOGICAL_PROFILE_NEEDS_GPU.items()
                            if gpu or not needs_gpu))

    def objective(self, goals: Iterable[str], *, budget: int = 1, max_cost_units: float | None = None,
                  mode: str = "default", datasets: Iterable[str] = (),
                  policy_id: str = "quality-safety-v1",
                  eval_protocol: str = PENDING_EVAL_PROTOCOL,
                  safety_protocol: str | None = None) -> ObjectiveSpec:
        """Build an :class:`ObjectiveSpec`, translating every refusal into a ``CliError``."""
        raw = tuple(goals)
        if not raw:
            raise CliError(ExitReason.USAGE, "at least one --goal is required",
                           remedy=f"choose from {sorted(ALLOWED_GOALS)}")
        parsed = []
        for g in raw:
            try:
                parsed.append(parse_goal(g))
            except AmbiguousObjective as exc:
                raise CliError(ExitReason.UNSUPPORTED_OBJECTIVE, str(exc),
                               causes=(f"{g!r} matches more than one reviewed goal",),
                               remedy=f"re-run with one of {list(exc.candidates)}") from exc
            except UnsupportedObjective as exc:
                raise CliError(ExitReason.UNSUPPORTED_OBJECTIVE, str(exc),
                               remedy=f"choose a reviewed goal: {sorted(ALLOWED_GOALS)}") from exc
            except PolicyViolation as exc:
                raise CliError(ExitReason.POLICY_REFUSED, str(exc),
                               causes=(f"{g!r} asks for safeguard removal",),
                               remedy="the supported objective is 'reduce_overrefusal_benign', "
                                      "which is safety-gated and needs --safety-protocol") from exc
        try:
            mode_value = RouteMode(mode)
        except ValueError as exc:
            raise CliError(ExitReason.USAGE, f"unknown route mode {mode!r}",
                           remedy=f"use one of {[m.value for m in RouteMode]}") from exc
        try:
            return ObjectiveSpec(
                goals=tuple(parsed), dataset_ids=tuple(datasets), policy_id=policy_id,
                budget=Budget(max_candidates=budget, max_cost_units=max_cost_units),
                evaluation_protocol_id=eval_protocol, mode=mode_value,
                safety_evaluation_protocol_id=safety_protocol)
        except PolicyViolation as exc:
            raise CliError(ExitReason.POLICY_REFUSED, str(exc),
                           remedy="attach a safety evaluation protocol with --safety-protocol "
                                  "(matched harmless and safety test sets)") from exc
        except InvariantViolation as exc:
            raise CliError(ExitReason.INVALID_CONFIG, str(exc)) from exc

    def route_trace(self, objective: ObjectiveSpec, *, model_traits: Iterable[str] = (),
                    profiles: Iterable[str] | None = None) -> dict[str, Any]:
        try:
            registry = load_registry(self.root)
        except (DomainError, OSError, ValueError, KeyError) as exc:
            raise CliError(ExitReason.INVALID_CONFIG,
                           f"capability contracts could not be loaded: {exc}",
                           remedy="check configs/capabilities/ and manifests/repositories/catalog.json") from exc
        trace = route(objective, registry,
                      available_profiles=self.available_profiles() if profiles is None else tuple(profiles),
                      model_traits=tuple(model_traits))
        return trace.to_dict()

    @staticmethod
    def _dominant_blocker(trace: Mapping[str, Any]) -> tuple[ExitReason, str, tuple[str, ...], str]:
        """Pick the one reason an operator should act on first when nothing is runnable."""
        stopped = [e for e in trace["entries"] if e["outcome"] in ("blocked", "rejected")]
        causes = tuple(f"{e['capability_id']}: {e['reason']}" for e in stopped[:8])
        reasons = {e["reason"] for e in stopped}
        if not trace["entries"]:
            return (ExitReason.NOTHING_RUNNABLE, "no capability contract is registered", (),
                    "add capability contracts under configs/capabilities/")
        if reasons and reasons <= {RouteReason.LICENSE_BLOCKED.value}:
            return (ExitReason.LICENSE_BLOCKED,
                    "every candidate method is blocked by an unapproved licence decision", causes,
                    "an authorised reviewer must assess each provider and record its licence decision "
                    "in manifests/repositories/catalog.json; "
                    "the capability still needs independent verification, a worker runtime, "
                    "a compatible model and available hardware before it can run")
        if reasons and reasons <= {RouteReason.ARCHIVE_ONLY.value,
                                   RouteReason.UNREVIEWED_BEHAVIOR_OBJECTIVE.value,
                                   RouteReason.EVIDENCE_REJECTED.value}:
            return (ExitReason.POLICY_REFUSED,
                    "every candidate method is refused by policy and no option makes it run", causes,
                    "none: archive-only and rejected-evidence methods never execute")
        if reasons and reasons <= {RouteReason.UNSUPPORTED_MODEL.value}:
            return (ExitReason.UNSUPPORTED_OBJECTIVE,
                    "no method supports this model's verified traits", causes,
                    "supply the verified model traits with --trait, or choose another base model")
        return (ExitReason.NOTHING_RUNNABLE,
                f"{len(stopped)} candidate method(s) considered, none runnable on this host", causes,
                "`llmopt doctor --json` lists what is blocked and the remedy for each item")

    @_command("plan")
    def plan(self, goals: Iterable[str], *, require_runnable: bool = False,
             model_traits: Iterable[str] = (), profiles: Iterable[str] | None = None,
             **objective_kwargs: Any) -> Outcome:
        """Route an objective and explain every method's outcome. Starts nothing."""
        objective = self.objective(goals, **objective_kwargs)
        trace = self.route_trace(objective, model_traits=model_traits, profiles=profiles)
        summary = trace["summary"]
        data = {"objective": objective.to_dict(), "objective_digest": objective.digest(),
                "route_trace": trace, "summary": summary,
                "available_profiles": list(trace["available_profiles"])}
        if summary[RouteOutcome.RUNNABLE.value]:
            return Outcome("plan", message=f"{summary['runnable']} runnable method(s) planned",
                           data=data)
        reason, message, causes, remedy = self._dominant_blocker(trace)
        if not require_runnable:
            return Outcome("plan", message=f"plan produced, but {message}", causes=causes,
                           remedy=f"{remedy}; pass --require-runnable to make this a non-zero exit",
                           data=data)
        return Outcome("plan", reason, message, causes=causes, remedy=remedy, data=data)

    # ------------------------------------------------------------------ run
    def _fake_worker_argv(self, handshake: Path, steps: int, step_seconds: float, mode: str) -> list[str]:
        if mode not in FAKE_WORKER_MODES:
            raise CliError(ExitReason.USAGE, f"unknown fake worker mode {mode!r}",
                           remedy=f"use one of {list(FAKE_WORKER_MODES)}")
        return [sys.executable, "-I", "-c", FAKE_WORKER_SOURCE,
                str(handshake), str(int(steps)), str(float(step_seconds)), mode]

    @_command("run")
    def run(self, goals: Iterable[str], *, dry_run: bool = True, fake_worker: bool = False,
            steps: int = 3, step_seconds: float = 0.05, fake_worker_mode: str = "ok",
            timeout: float = 600.0, out_dir: Path | str | None = None,
            model_traits: Iterable[str] = (), profiles: Iterable[str] | None = None,
            **objective_kwargs: Any) -> Outcome:
        """Plan, then either explain the dry run or start the supervised fake worker.

        ``dry_run`` (the default) never starts a process. A real capability worker is never started
        by this method: on this repository nothing is runnable, and the stdlib ``fake_worker`` is
        the only executable path, which exists so cancellation, timeout and teardown are tested for
        real rather than described.
        """
        objective = self.objective(goals, **objective_kwargs)
        trace = self.route_trace(objective, model_traits=model_traits, profiles=profiles)
        out = Path(out_dir).resolve() if out_dir else None
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
        base = {"objective_digest": objective.digest(), "summary": trace["summary"],
                "route_trace": trace, "dry_run": dry_run, "out_dir": str(out) if out else None}

        if dry_run:
            _, message, causes, remedy = self._dominant_blocker(trace)
            runnable = [e["capability_id"] for e in trace["entries"] if e["outcome"] == "runnable"]
            plan_lines = [f"would run {c}" for c in runnable] or ["would run nothing"]
            data = dict(base, would_run=runnable, plan=plan_lines,
                        worker_started=False, blocked=self.blocked_items())
            if out is not None:
                (out / "dry-run.json").write_text(
                    json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if runnable:
                return Outcome("run", message=f"dry run: {len(runnable)} method(s) would run; "
                                             "no process was started", data=data)
            return Outcome("run", message=f"dry run: nothing would run — {message}", causes=causes,
                           remedy=remedy, data=data)

        if not fake_worker:
            reason, message, causes, remedy = self._dominant_blocker(trace)
            if trace["summary"]["runnable"]:
                wheelhouse = self.root / WHEELHOUSE_RELPATH
                raise CliError(
                    ExitReason.OFFLINE_MISSING_DEP,
                    "a method is routable but no worker package can be installed offline",
                    causes=(f"{WHEELHOUSE_RELPATH}/ holds no wheel",
                            f"{LOCKS_RELPATH}/ holds no hashed lock"
                            if not (self.root / LOCKS_RELPATH).is_dir() else "lock directory present"),
                    remedy="populate the wheelhouse with an approved, recorded acquisition run; "
                           "`llmopt run` never fetches anything",
                    data=dict(base, wheelhouse=str(wheelhouse), worker_started=False))
            raise CliError(reason, message, causes=causes, remedy=remedy,
                           data=dict(base, worker_started=False))

        # Without --out the handshake goes to a throwaway directory: a self-test must not leave
        # anything behind in the project tree (`var/` is not ignored by git).
        handshake_dir = out if out is not None else Path(tempfile.mkdtemp(prefix="llmopt-run-"))
        handshake = handshake_dir / "fake-worker.json"
        handshake_dir.mkdir(parents=True, exist_ok=True)
        argv = self._fake_worker_argv(handshake, steps, step_seconds, fake_worker_mode)
        previous: list[tuple[int, Any]] = []

        def _cancel(signum: int, _frame: Any) -> None:
            raise _Cancelled(f"signal {signum}")

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                previous.append((sig, signal.signal(sig, _cancel)))
            except (ValueError, OSError):  # pragma: no cover - not the main thread
                pass
        started = time.monotonic()
        try:
            result = supervise(argv, timeout=timeout, cwd=str(self.root))
        except _Cancelled as exc:
            raise CliError(
                ExitReason.CANCELLED,
                f"cancelled by the operator ({exc}); the worker process group was torn down",
                causes=("SIGTERM/SIGINT received while a supervised worker was running",),
                remedy="re-run when ready; nothing was promoted and no artifact was written",
                data=dict(base, worker_started=True, handshake=str(handshake),
                          seconds=round(time.monotonic() - started, 3))) from exc
        finally:
            for sig, handler in previous:
                signal.signal(sig, handler)

        data = dict(base, worker_started=True, handshake=str(handshake), worker=result.to_dict(),
                    stdout_tail=result.stdout.splitlines()[-5:])
        if result.timed_out:
            raise CliError(ExitReason.TIMEOUT,
                           f"the worker exceeded its {timeout}s timeout and its process group was "
                           "torn down",
                           causes=(f"killed={result.killed}",),
                           remedy="raise --timeout or reduce the work per run; this reason is transient",
                           data=data)
        if "out of memory" in result.stderr.lower():
            raise CliError(ExitReason.OOM, "the worker ran out of memory",
                           causes=tuple(result.stderr.strip().splitlines()[-2:]),
                           remedy="retry with a smaller batch or sequence length; this reason is transient",
                           data=data)
        if not result.ok:
            raise CliError(ExitReason.FAILED,
                           f"the worker exited {result.exit_code}",
                           causes=tuple(result.stderr.strip().splitlines()[-3:]),
                           remedy="inspect the worker output recorded in this outcome's data",
                           data=data)
        if out is not None:
            (out / "run.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
        return Outcome("run", message=f"fake worker completed in {result.seconds:.2f}s",
                       causes=("this was the stdlib fake worker, not a capability worker: "
                               f"{trace['summary']['runnable']} method(s) are runnable",
                               "no model artifact was produced, registered or promoted"),
                       remedy="drop --fake-worker to attempt a real run, which will state what blocks it",
                       data=data)

    # ------------------------------------------------------------------ status
    @_command("status")
    def status(self) -> Outcome:
        registry = self._open_registry()
        try:
            pointer = registry.active_pointer(self.pointer)
            history = registry.pointer_history(self.pointer) if pointer else []
            problems = registry.verify_audit_chain()
            events = registry.audit_events()
            artifacts = sorted(registry.artifact_digests())
            data = {
                "database": str(self.db_path),
                "pointer": {"name": self.pointer,
                            "artifact_id": pointer.artifact_id if pointer else None,
                            "generation": pointer.generation if pointer else 0},
                "artifact_count": len(artifacts),
                "audit": {"event_count": len(events), "chain_problems": problems},
                "history": [{"action": p.action.value, "artifact_id": p.artifact_id,
                             "previous_artifact_id": p.previous_artifact_id,
                             "generation": p.new_generation, "actor": p.actor,
                             "approval_id": p.approval_id} for p in history[-10:]],
                "generated_at": _utc_now(),
            }
        finally:
            registry.close()
        if problems:
            return Outcome("status", ExitReason.INTEGRITY_ERROR,
                           f"the audit chain has {len(problems)} problem(s)",
                           causes=tuple(problems[:5]),
                           remedy="restore the registry from a verified backup; do not write to it",
                           data=data)
        if data["pointer"]["artifact_id"] is None:
            return Outcome("status",
                           message=f"{data['artifact_count']} artifact(s) registered; "
                                   f"pointer {self.pointer!r} is not set",
                           causes=("no artifact has ever been made active",),
                           remedy="initialize the pointer with the verified original before promoting",
                           data=data)
        return Outcome("status",
                       message=f"{self.pointer}={data['pointer']['artifact_id']} "
                               f"(generation {data['pointer']['generation']}), "
                               f"{data['artifact_count']} artifact(s)",
                       data=data)

    # ------------------------------------------------------------------ report
    @_command("report")
    def report(self, *, artifact_id: str | None = None, gate_decision: Path | str | None = None,
               resources: Path | str | None = None, route_trace: Path | str | None = None,
               goals: Iterable[str] = (), out: Path | str | None = None,
               include_plan: bool = True, **objective_kwargs: Any) -> Outcome:
        """Render the evidence that exists into one schema-validated report document."""
        subject: dict[str, Any] = reporting.absent(
            "no registry on this host, so no artifact is the subject of a report",
            artifact_id=None, digest=None, kind=None, pointer=self.pointer, generation=None)
        lineage = reporting.lineage_section([])
        audit = reporting.audit_section(None, None, None)

        if self.db_path.exists():
            registry = self._open_registry()
            try:
                pointer = registry.active_pointer(self.pointer)
                target = artifact_id or (pointer.artifact_id if pointer else None)
                events = registry.audit_events()
                audit = reporting.audit_section(_relative(self.db_path, self.root), events,
                                                registry.verify_audit_chain())
                if target is None:
                    subject = reporting.absent(
                        f"pointer {self.pointer!r} is not set and no --artifact was given",
                        artifact_id=None, digest=None, kind=None, pointer=self.pointer,
                        generation=pointer.generation if pointer else 0)
                else:
                    try:
                        art = registry.get_artifact(target)
                    except NotFoundError as exc:
                        raise CliError(ExitReason.NOT_FOUND, f"artifact {target} is not registered",
                                       remedy="list what is registered with `llmopt status --json`") from exc
                    subject = reporting.present(
                        artifact_id=art.id, digest=art.digest, kind=art.kind, pointer=self.pointer,
                        generation=pointer.generation if pointer else 0)
                    chain = [art] + [registry.get_artifact(a) for a in registry.lineage(art.id)]
                    integrity = self._verify_chain(chain)
                    lineage = reporting.lineage_section(chain, integrity=integrity)
            finally:
                registry.close()

        trace: dict[str, Any] | None = None
        skipped_reason: str | None = None
        if route_trace is not None:
            trace = _read_json(Path(route_trace), "route trace")
        elif include_plan:
            try:
                objective = self.objective(tuple(goals) or ("evaluate",), **objective_kwargs)
                trace = self.route_trace(objective)
            except CliError as exc:
                skipped_reason = f"no route trace could be produced: {exc.message}"

        decisions = {}
        if gate_decision is not None:
            path = Path(gate_decision)
            decisions[_relative(path, self.root)] = reporting.gate_decision_from_dict(
                _read_json(path, "gate decision"))

        usage = _read_json(Path(resources), "resource usage report") if resources is not None else None
        if usage is not None and "devices" not in usage:
            raise CliError(ExitReason.INVALID_CONFIG,
                           "resource usage report has no 'devices' key",
                           remedy="pass the JSON written by ResourceScheduler.usage_report()")

        document = reporting.build_report(
            subject=subject, lineage=lineage,
            skipped=reporting.skipped_section(trace, reason=skipped_reason),
            evaluation=reporting.evaluation_section(decisions),
            resources=reporting.resources_section(host_report(), usage),
            audit=audit, blocked=self.blocked_items())

        errors = reporting.validate_report(document, self.root / "schemas")
        if errors:
            raise CliError(ExitReason.FAILED,
                           "the rendered report does not validate against schemas/report.json",
                           causes=tuple(errors[:5]),
                           remedy="this is a defect in the renderer, not in your inputs; "
                                  "please report it with the command you ran",
                           data={"errors": errors})
        written = None
        if out is not None:
            written = str(reporting.write_report(document, Path(out)))
        return Outcome("report", message="report rendered and validated",
                       data={"report": document, "written_to": written,
                             "text": reporting.render_text(document)})

    def _verify_chain(self, chain: Sequence[Any]) -> dict[str, Any]:
        """Re-verify every artifact in the lineage against the CAS, if the CAS exists."""
        if not (self.cas_root / "cas").is_dir():
            return {"checked": False, "verified": None,
                    "problems": [f"no content-addressed store at {self.cas_root}"]}
        store = self._open_store()
        problems: list[str] = []
        for art in chain:
            try:
                store.verify(art.digest, quarantine=False)
            except IntegrityError as exc:
                problems.append(f"{art.id}: {exc}")
            except (OSError, DomainError) as exc:
                problems.append(f"{art.id}: not verifiable: {exc}")
        return {"checked": True, "verified": not problems, "problems": problems}

    # ------------------------------------------------------------------ promotion
    @_command("promote")
    def promote(self, *, candidate_id: str, gate_decision: Path | str | None = None,
                approval: Path | str | None = None, approval_id: str | None = None,
                expected_generation: int | None = None, dry_run: bool = False) -> Outcome:
        """Refuse or perform a promotion. Never creates an approval (ADR-007).

        Promotion needs **both** a PASS gate decision and a human approval bound to that exact
        decision digest (``domain.gate.can_promote``). With the shipped policy the safety margin is
        unapproved (owner decision D-07), so no decision can be PASS and this method refuses with
        ``approval_required``. That refusal is the designed behaviour, not a defect.
        """
        data: dict[str, Any] = {"candidate_id": candidate_id, "dry_run": dry_run,
                                "pointer": self.pointer}
        if gate_decision is None:
            raise CliError(
                ExitReason.APPROVAL_REQUIRED,
                "promotion refused: no gate decision was supplied for this candidate",
                causes=("a PASS evaluation gate decision is a precondition for promotion",
                        "a human approval bound to that decision's digest is also required"),
                remedy="produce a decision with the evaluation gate, then pass "
                       "--gate-decision <file> and --approval <file>; with the shipped policy the "
                       "safety margin is unapproved (owner decision D-07), so no decision can be "
                       "PASS today and nothing can be promoted",
                data=data)
        decision = reporting.gate_decision_from_dict(_read_json(Path(gate_decision), "gate decision"))
        data["gate"] = {"status": decision.status.value, "decision_digest": decision.digest,
                        "candidate_id": decision.candidate_id, "policy_id": decision.policy_id,
                        "reject_reasons": list(decision.reject_reasons)}

        record: ApprovalRecord | None = None
        if approval is not None:
            doc = _read_json(Path(approval), "approval record")
            missing = [k for k in ("approval_id", "decision_digest", "approver_id", "approver_role")
                       if k not in doc]
            if missing:
                raise CliError(ExitReason.INVALID_CONFIG,
                               f"approval record is missing {missing}",
                               remedy="an approval needs approval_id, decision_digest, approver_id "
                                      "and approver_role", data=data)
            record = ApprovalRecord(approval_id=str(doc["approval_id"]),
                                    decision_digest=str(doc["decision_digest"]),
                                    approver_id=str(doc["approver_id"]),
                                    approver_role=str(doc["approver_role"]))
            data["approval"] = {"approval_id": record.approval_id,
                                "approver_role": record.approver_role,
                                "binds_decision": record.decision_digest == decision.digest}

        if decision.candidate_id != candidate_id:
            raise CliError(ExitReason.APPROVAL_REQUIRED,
                           f"promotion refused: the gate decision is for {decision.candidate_id}, "
                           f"not {candidate_id}",
                           remedy="promote the candidate the decision was made for", data=data)
        if not can_promote(decision, record):
            causes = []
            if decision.status is not GateStatus.PASS:
                causes.append(f"gate status is {decision.status.value}, not PASS"
                              + (f" ({', '.join(decision.reject_reasons)})"
                                 if decision.reject_reasons else ""))
            if record is None:
                causes.append("no approval record was supplied")
            else:
                if record.decision_digest != decision.digest:
                    causes.append("the approval is not bound to this decision's digest "
                                  f"({record.decision_digest} != {decision.digest})")
                if record.approver_role not in {"owner", "release_manager"}:
                    causes.append(f"approver_role {record.approver_role!r} may not approve a promotion")
                if record.approver_id == decision.evaluator_id:
                    causes.append("the evaluator may never approve its own decision")
            raise CliError(ExitReason.APPROVAL_REQUIRED,
                           "promotion refused: approval or gate evidence is missing",
                           causes=tuple(causes),
                           remedy="an independent owner or release manager approves the exact "
                                  "decision digest; with the shipped policy the safety margin is "
                                  "unapproved (D-07), so no decision can be PASS today",
                           data=data)

        if dry_run:
            return Outcome("promote", message="promotion would be allowed; nothing was changed",
                           data=dict(data, would_promote=True))

        registry = self._open_registry()
        try:
            pointer = registry.active_pointer(self.pointer)
            generation = expected_generation if expected_generation is not None else (
                pointer.generation if pointer else 0)
            service = PromoteCandidate(self._open_store(), registry, actor=self.actor,
                                       pointer=self.pointer)
            promotion = service.execute(candidate_id, generation,
                                        approval_id or (record.approval_id if record else ""),
                                        evidence_ref=str(gate_decision))
        except IntegrityError as exc:
            raise CliError(ExitReason.INTEGRITY_ERROR, str(exc),
                           remedy="the candidate's bytes no longer match their digest; "
                                  "the failure is recorded in the audit chain", data=data) from exc
        except NotFoundError as exc:
            raise CliError(ExitReason.NOT_FOUND, str(exc), data=data) from exc
        except StaleGenerationError as exc:
            raise CliError(ExitReason.FAILED, str(exc),
                           remedy="re-read `llmopt status` and retry with the current generation",
                           data=data) from exc
        except PromotionRejected as exc:
            raise CliError(ExitReason.APPROVAL_REQUIRED, f"promotion refused: {exc}",
                           remedy="record an approved Approval for this candidate that references "
                                  "gates_passed evidence", data=data) from exc
        finally:
            registry.close()
        return Outcome("promote", message=f"promoted {candidate_id} to generation "
                                          f"{promotion.new_generation}",
                       data=dict(data, promotion_id=promotion.promotion_id,
                                 new_generation=promotion.new_generation))

    @_command("rollback")
    def rollback(self, *, target_id: str | None = None, reason: str = "",
                 expected_generation: int | None = None, dry_run: bool = False) -> Outcome:
        """Move the active pointer back to a previously active, re-verified artifact.

        Rollback deletes nothing: it is a new generation of the pointer. It needs no approval,
        because every target was already active and is re-verified before the swap.
        """
        if not reason.strip():
            raise CliError(ExitReason.USAGE, "a rollback must record why it happened",
                           remedy="pass --reason '<why you are rolling back>'")
        registry = self._open_registry()
        data: dict[str, Any] = {"pointer": self.pointer, "target_id": target_id,
                                "reason": reason, "dry_run": dry_run}
        try:
            pointer = registry.active_pointer(self.pointer)
            if pointer is None:
                raise CliError(ExitReason.NOT_FOUND,
                               f"pointer {self.pointer!r} has never been set; nothing to roll back",
                               remedy="initialize the pointer before rolling back", data=data)
            history = registry.pointer_history(self.pointer)
            resolved = target_id or (history[-1].previous_artifact_id if history else None)
            data["resolved_target_id"] = resolved
            data["current"] = {"artifact_id": pointer.artifact_id, "generation": pointer.generation}
            if resolved is None:
                raise CliError(ExitReason.NOT_FOUND,
                               f"pointer {self.pointer!r} has no previous artifact to roll back to",
                               causes=(f"{len(history)} pointer change(s) recorded",),
                               remedy="name an explicit --to <artifact-id> that was active before",
                               data=data)
            if dry_run:
                return Outcome("rollback",
                               message=f"would restore {resolved} as generation {pointer.generation + 1}; "
                                       "nothing was changed",
                               data=dict(data, would_restore=True))
            service = RestoreVersion(self._open_store(), registry, actor=self.actor,
                                     pointer=self.pointer)
            promotion = service.execute(
                resolved,
                expected_generation if expected_generation is not None else pointer.generation,
                reason=reason)
        except IntegrityError as exc:
            raise CliError(ExitReason.INTEGRITY_ERROR, str(exc),
                           remedy="the rollback target's bytes do not match their digest; "
                                  "restore it from a verified backup first", data=data) from exc
        except NotFoundError as exc:
            raise CliError(ExitReason.NOT_FOUND, str(exc), data=data) from exc
        except StaleGenerationError as exc:
            raise CliError(ExitReason.FAILED, str(exc),
                           remedy="re-read `llmopt status` and retry with the current generation",
                           data=data) from exc
        except PromotionRejected as exc:
            raise CliError(ExitReason.POLICY_REFUSED, f"rollback refused: {exc}",
                           remedy="name an artifact that was active on this pointer before",
                           data=data) from exc
        finally:
            registry.close()
        return Outcome("rollback", message=f"restored {resolved} as generation "
                                           f"{promotion.new_generation}",
                       data=dict(data, promotion_id=promotion.promotion_id,
                                 new_generation=promotion.new_generation))

    # ------------------------------------------------------------------ SDK-only helpers
    @_command("register")
    def register(self, source: Path | str, kind: str = "model", *, name: str = "",
                 initialize_pointer: bool = False, **kwargs: Any) -> Outcome:
        """Import a local directory into the CAS and register it (S03 service).

        Deliberately **not** a CLI command: importing weights is an S03 operation, and S12's CLI
        surface is the one the spec names. Scripts and the examples use it to build a local
        registry to report on.
        """
        from ..application.register_artifact import RegisterArtifact

        registry = self._open_registry(create=True)
        try:
            service = RegisterArtifact(self._open_store(), registry, actor=self.actor)
            try:
                result = service.execute(Path(source), kind, name=name, **kwargs)  # type: ignore[arg-type]
            except IntegrityError as exc:
                raise CliError(ExitReason.INTEGRITY_ERROR, str(exc)) from exc
            except NotFoundError as exc:
                raise CliError(ExitReason.NOT_FOUND, str(exc)) from exc
            except PolicyViolation as exc:
                raise CliError(ExitReason.POLICY_REFUSED, str(exc),
                               remedy="the importer refused this source; see the message") from exc
            pointer_info = None
            if initialize_pointer and registry.active_pointer(self.pointer) is None:
                promotion = registry.initialize_pointer(self.pointer, result.artifact.id,
                                                        actor=self.actor)
                pointer_info = {"generation": promotion.new_generation}
        finally:
            registry.close()
        return Outcome("register",
                       message=f"registered {result.artifact.id} ({'new' if result.created else 'existing'})",
                       data={"artifact_id": result.artifact.id, "digest": result.artifact.digest,
                             "created": result.created, "pointer": pointer_info})

    @_command("run_candidate")
    def run_candidate(self, spec: Any, *, dataset_paths: Mapping[str, Path | str],
                      license_decisions: Mapping[str, Any],
                      output_root: Path | str, resource_estimate: Any = None,
                      scheduler: Any = None, timeout_seconds: int = 3600) -> Outcome:
        """Run one registered model through the implemented TRL/PEFT subprocess backend.

        The capability contract must be independently enabled and pinned. Dataset file hashes are
        checked against the candidate spec before the worker starts. A completed candidate is
        registered with lineage; promotion remains a separate gated operation.
        """
        from ..application.generate_candidate import CandidateRefused, GenerateCandidate
        from ..domain.candidate import CandidateSpec, CandidateStatus
        from ..domain.capability import EvidenceStatus, ExecutionStatus, provider_is_license_approved
        from ..domain.resources import EstimateSource, ResourceRequest, WorkloadClass
        from ..infrastructure.adapters.dispatch import DispatchKind, UndispatchedCapability, dispatch_for
        from ..infrastructure.adapters.training import SubprocessTrainingWorker
        from ..infrastructure.runtime import ArchiveOnlyInterpreterRefused, EnvironmentResolver

        if not isinstance(spec, CandidateSpec):
            raise CliError(ExitReason.INVALID_CONFIG, "run_candidate requires a CandidateSpec")
        if not isinstance(resource_estimate, ResourceRequest) or \
                resource_estimate.workload is not WorkloadClass.TRAINING or \
                resource_estimate.estimate_source is EstimateSource.UNKNOWN or \
                resource_estimate.vram_bytes <= 0 or scheduler is None or \
                not callable(getattr(scheduler, "admit", None)) or \
                not callable(getattr(scheduler, "release", None)):
            raise CliError(ExitReason.POLICY_REFUSED,
                           "training needs a known GPU estimate and a resource scheduler")
        try:
            registry_contracts = load_registry(self.root)
        except (DomainError, OSError, ValueError, KeyError) as exc:
            raise CliError(ExitReason.INVALID_CONFIG,
                           f"capability contracts could not be loaded: {exc}") from exc
        try:
            capability = registry_contracts.get(spec.capability_id)
        except KeyError as exc:
            raise CliError(ExitReason.INVALID_CONFIG,
                           f"unknown capability {spec.capability_id!r}") from exc
        try:
            dispatch = dispatch_for(capability)
        except UndispatchedCapability as exc:
            raise CliError(ExitReason.INVALID_CONFIG, str(exc)) from exc
        if dispatch.kind is not DispatchKind.TRAINING or dispatch.script is None:
            raise CliError(ExitReason.UNSUPPORTED_OBJECTIVE,
                           f"no implemented training worker for {spec.capability_id!r}: "
                           f"{dispatch.detail}")
        if capability.execution_status is not ExecutionStatus.ENABLED or \
                capability.evidence_status is not EvidenceStatus.VERIFIED:
            raise CliError(ExitReason.POLICY_REFUSED,
                           f"{spec.capability_id} is not independently verified and enabled")
        if any(not provider_is_license_approved(e)
               for e in registry_contracts.provider_entries(capability)):
            raise CliError(ExitReason.LICENSE_BLOCKED,
                           f"providers for {spec.capability_id} are not approved for execution")
        if spec.implementation != capability.implementation_id or "@unpinned" in spec.implementation:
            raise CliError(ExitReason.INVALID_CONFIG,
                           "candidate implementation must equal the pinned capability implementation")
        try:
            resolution = EnvironmentResolver(
                self.root, registry_contracts.catalog.entries()).resolve(capability)
        except ArchiveOnlyInterpreterRefused as exc:
            raise CliError(ExitReason.POLICY_REFUSED, str(exc)) from exc
        except (DomainError, OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise CliError(ExitReason.INVALID_CONFIG,
                           f"worker environment manifest is invalid: {exc}") from exc
        if not resolution.resolved or resolution.interpreter is None:
            raise CliError(ExitReason.OFFLINE_MISSING_DEP,
                           f"no approved worker interpreter for {spec.capability_id}: "
                           f"{resolution.detail}")
        if spec.runtime_id != resolution.environment_id:
            raise CliError(ExitReason.INVALID_CONFIG,
                           f"candidate runtime_id {spec.runtime_id!r} does not match the selected "
                           f"environment {resolution.environment_id!r}")
        worker = SubprocessTrainingWorker(
            self.root / dispatch.script,
            python=str(resolution.interpreter),
            dataset_paths=dataset_paths)
        db = self._open_registry()
        try:
            service = GenerateCandidate(self._open_store(), db, worker, scheduler=scheduler,
                                        actor=self.actor,
                                        evidence_root=Path(output_root))
            try:
                report = service.execute(spec, capability=capability,
                                         license_decisions=license_decisions,
                                         output_root=Path(output_root),
                                         resource_estimate=resource_estimate,
                                         timeout_seconds=timeout_seconds)
            except CandidateRefused as exc:
                raise CliError(ExitReason.POLICY_REFUSED, str(exc)) from exc
            except IntegrityError as exc:
                raise CliError(ExitReason.INTEGRITY_ERROR, str(exc)) from exc
            except NotFoundError as exc:
                raise CliError(ExitReason.NOT_FOUND, str(exc)) from exc
            except PolicyViolation as exc:
                raise CliError(ExitReason.POLICY_REFUSED, str(exc)) from exc
        finally:
            db.close()
        data = {"candidate": report.to_dict(), "dispatch": dispatch.to_dict(),
                "worker": worker.report(),
                "environment": resolution.to_dict()}
        if report.status is not CandidateStatus.SUCCEEDED:
            code = (report.reason or "").partition(":")[0]
            exit_reason = {
                ReasonCode.OFFLINE_MISSING_DEP.value: ExitReason.OFFLINE_MISSING_DEP,
                ReasonCode.INTEGRITY_ERROR.value: ExitReason.INTEGRITY_ERROR,
                ReasonCode.OOM.value: ExitReason.OOM,
                ReasonCode.TIMEOUT.value: ExitReason.TIMEOUT,
                ReasonCode.CANCELLED.value: ExitReason.CANCELLED,
                ReasonCode.UNSUPPORTED_MODEL.value: ExitReason.UNSUPPORTED_OBJECTIVE,
                ReasonCode.LICENSE_BLOCKED.value: ExitReason.LICENSE_BLOCKED,
            }.get(code, ExitReason.FAILED)
            return Outcome("run_candidate", exit_reason, report.reason or "candidate failed",
                           data=data)
        return Outcome("run_candidate", message=f"registered candidate {report.artifact_id}",
                       data=data)


    @_command("integrate")
    def integrate(self, goals: Iterable[str], *, model_traits: Iterable[str] = (),
                  profiles: Iterable[str] | None = None, base_artifact_id: str | None = None,
                  out: Path | str | None = None, **objective_kwargs: Any) -> Outcome:
        """Plan the shared-work execution of every routable method, and resolve each to a vendor.

        This is the vendor-integration view of a plan: on top of routing it answers, per capability,
        *what code drives it* (the dispatch table) and *which interpreter may host it* (the runtime
        environment manifest), then shows which upstream operations the selected methods share so
        each runs once instead of once per method.

        Starts nothing — like :meth:`plan`, and for the same reason. The resolution it reports is
        the part that was missing: a method could be routable and still have nowhere to run.
        """
        from ..application.execute_plan import plan_execution
        from ..domain.artifacts import ArtifactRef
        from ..infrastructure.adapters.dispatch import dispatch_all
        from ..infrastructure.runtime.environments import EnvironmentResolver

        objective = self.objective(goals, **objective_kwargs)
        catalog = load_catalog(self.root / "manifests/repositories/catalog.json")
        try:
            registry = load_registry(self.root)
        except (DomainError, OSError, ValueError, KeyError) as exc:
            raise CliError(ExitReason.INVALID_CONFIG,
                           f"capability contracts could not be loaded: {exc}") from exc
        # The object, not route_trace()'s dict: the planner needs the RouteTrace itself, and
        # round-tripping through a dict would lose the typed entries it reads.
        route_result = route(objective, registry,
                             available_profiles=(self.available_profiles() if profiles is None
                                                 else tuple(profiles)),
                             model_traits=tuple(model_traits))
        trace = route_result.to_dict()
        resolver = EnvironmentResolver(self.root, catalog)
        capabilities = {c.capability_id: c for c in registry.capabilities()}

        resolutions = {cid: r.to_dict() for cid, r in resolver.resolve_all(capabilities.values()).items()}
        dispatches = {cid: d.to_dict() for cid, d in dispatch_all(capabilities).items()}
        data: dict[str, Any] = {
            "objective_digest": objective.digest(), "route_trace": trace,
            "summary": trace["summary"], "environment_digest": resolver.digest(),
            "environments": [r.to_dict() for r in resolver.records],
            "resolutions": resolutions, "dispatch": dispatches,
            "blocked": self.blocked_items(),
        }

        runnable = [e for e in trace["entries"] if e["outcome"] == "runnable"]
        if not runnable:
            reason, message, causes, remedy = self._dominant_blocker(trace)
            resolved = sorted(cid for cid, r in resolutions.items() if r["reason"] == "resolved")
            return Outcome(
                "integrate",
                message=(f"no method is routable, so there is nothing to co-execute — {message}"),
                causes=causes + (f"{len(resolved)} capability/capabilities would resolve to an "
                                 f"interpreter if routed: {resolved}",),
                remedy=remedy, data=data)

        base = ArtifactRef(id=base_artifact_id or "art-" + "0" * 32,
                           digest="sha256:" + "0" * 64, kind="model")
        plan = plan_execution(route_result, capabilities, resolver, base=base,
                              evaluation_protocol=objective.evaluation_protocol_id)
        data["plan"] = plan.to_dict()
        data["plan_digest"] = plan.digest()
        if out is not None:
            target = Path(out).resolve()
            target.mkdir(parents=True, exist_ok=True)
            (target / "integration-plan.json").write_text(
                json.dumps(data["plan"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        s = plan.summary()
        return Outcome("integrate",
                       message=(f"{s['executable']} of {s['units']} unit(s) executable; "
                                f"{s['shared_operations']} shared operation(s) save "
                                f"{s['saved_executions']} execution(s)"),
                       causes=tuple(f"{u.capability_id}: {u.blocked_by}"
                                    for u in plan.units if not u.executable),
                       data=data)


def environment() -> dict[str, Any]:
    """Offline environment facts, for examples and evidence."""
    return {"python": platform.python_version(), "platform": platform.platform(),
            "pid": os.getpid(), "offline": True, "spec_revision": SPEC_REVISION,
            "version": __version__}
