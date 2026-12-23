"""``llmopt`` command-line entry point.

Only implemented commands are registered (spec S12 gate: no advertised unimplemented command).
Every command here is offline; none fetches, installs or executes vendored code.

The operational commands are thin renderers over ``llm_optimizer.api.LocalOptimizer``: the CLI
decides nothing the SDK does not, so the two surfaces cannot drift. The process exit status is
always ``outcome.exit_code`` from the documented contract in ``api.exit_reasons`` — see
``docs/operator/exit-codes.md`` or run ``llmopt contract``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from .. import SPEC_REVISION, __version__
from ..api import CliError, ExitReason, LocalOptimizer, Outcome
from ..domain.artifacts import GateStatus, Track
from ..domain.catalog import EXPECTED_CATALOG_SIZE, load_catalog
from ..infrastructure.schema_validation import load_schema, validate_file
from ..infrastructure.security.offline import network_disabled

EXIT_OK = ExitReason.OK.code
EXIT_FAILED = ExitReason.FAILED.code
EXIT_USAGE = ExitReason.USAGE.code

FORBIDDEN_IN_CORE = ("torch", "transformers")

# Worked examples, used to build each command's help epilog *and* executed by
# tests/unit/test_s12_sdk_cli.py, so help can never describe an interface that does not exist.
# Placeholders are substituted by the test harness and by examples/cli_tour.py.
EXAMPLES: dict[str, tuple[str, ...]] = {
    "version": ("llmopt version",),
    "contract": ("llmopt contract", "llmopt contract --json"),
    "doctor": ("llmopt doctor", "llmopt doctor --json"),
    "catalog list": ("llmopt catalog list", "llmopt catalog list --track archive_only"),
    "schema validate": ("llmopt schema validate report <REPORT>",),
    "stage status": ("llmopt stage status --stage S08",),
    "plan": (
        "llmopt plan --goal improve_coding",
        "llmopt plan --goal merge_compatible --budget 2 --json",
        "llmopt plan --goal improve_coding --require-runnable",
    ),
    "run": (
        "llmopt run --goal improve_coding --dry-run",
        "llmopt run --goal improve_coding --dry-run --out <OUT>",
        "llmopt run --goal improve_coding --execute --fake-worker --steps 2 --out <OUT>",
    ),
    "integrate": (
        "llmopt integrate --goal merge_compatible",
        "llmopt integrate --goal merge_compatible --json",
        "llmopt integrate --goal improve_coding --trait verified_base_lineage --out <OUT>",
    ),
    "status": ("llmopt status --db <DB>", "llmopt status --db <DB> --json"),
    "report": (
        "llmopt report --db <DB>",
        "llmopt report --db <DB> --artifact <ARTIFACT> --out <OUT>/report.json",
        "llmopt report --db <DB> --gate-decision <DECISION> --json",
    ),
    "promote": (
        "llmopt promote --db <DB> --candidate <ARTIFACT>",
        "llmopt promote --db <DB> --candidate <ARTIFACT> --gate-decision <DECISION> --approval <APPROVAL>",
    ),
    "rollback": (
        "llmopt rollback --db <DB> --reason 'quality regression on dev' --dry-run",
        "llmopt rollback --db <DB> --to <ARTIFACT> --reason 'quality regression on dev'",
    ),
}


def _epilog(command: str) -> str:
    return "examples:\n" + "\n".join(f"  {line}" for line in EXAMPLES[command])


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve()


def _as_json(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "json", False))


def _optimizer(args: argparse.Namespace) -> LocalOptimizer:
    return LocalOptimizer(_root(args), db_path=getattr(args, "db", None),
                          cas_root=getattr(args, "cas", None),
                          actor=getattr(args, "actor", "operator"),
                          pointer=getattr(args, "pointer", "active_model"))


def _emit(outcome: Outcome, args: argparse.Namespace, *, text: str | None = None) -> int:
    """Print an outcome and return its exit code. ``--json`` prints exactly one JSON object."""
    if _as_json(args):
        print(outcome.to_json())
    else:
        if text is not None:
            print(text)
        stream = sys.stdout if outcome.ok else sys.stderr
        print(outcome.render_text(), file=stream)
    return outcome.exit_code


def _sdk(call: Callable[[], Outcome], args: argparse.Namespace, command: str, *,
         text_key: str | None = None) -> int:
    """Run one SDK call, turning an operational refusal into a rendered outcome."""
    try:
        outcome = call()
    except CliError as exc:
        return _emit(Outcome.failure(command, exc), args)
    text = None
    if text_key and not _as_json(args):
        text = outcome.data.get(text_key)
    return _emit(outcome, args, text=text)


# --------------------------------------------------------------------------- commands


def cmd_version(args: argparse.Namespace) -> int:
    print(json.dumps({"llm_optimizer": __version__, "spec_revision": SPEC_REVISION}))
    return EXIT_OK


def cmd_contract(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    outcome = optimizer.contract()
    if _as_json(args):
        print(outcome.to_json())
        return outcome.exit_code
    data = outcome.data
    print(f"{data['tool']} {data['version']} (spec {data['spec_revision']}), offline by default")
    print("commands:")
    for name in data["commands"]:
        print(f"  {name}")
    print("exit reasons:")
    for row in data["exit_reasons"]:
        retry = " (retryable)" if row["retryable"] else ""
        print(f"  {row['exit_code']:>3}  {row['exit_reason']:<22} "
              f"reason_code={row['reason_code'] or '-':<20} {row['summary']}{retry}")
    print("compatibility:")
    for line in data["compatibility"]:
        print(f"  - {line}")
    return outcome.exit_code


def cmd_doctor(args: argparse.Namespace) -> int:
    """Environment and invariant report. Blocked work is reported, never asserted."""
    optimizer = _optimizer(args)
    outcome = optimizer.doctor()
    # A heavy library imported into the core process is a CLI-level invariant, checked here
    # because only this process can observe it.
    loaded = [m for m in FORBIDDEN_IN_CORE if m in sys.modules]
    data = dict(outcome.data)
    checks = list(data["checks"])
    checks.append({"check": "core_has_no_heavy_imports", "ok": not loaded, "detail": ",".join(loaded)})
    try:
        entries = load_catalog(_root(args) / "manifests/repositories/catalog.json")
        checks.append({"check": "catalog_size", "ok": len(entries) == EXPECTED_CATALOG_SIZE,
                       "detail": str(len(entries))})
    except Exception as exc:  # report, never crash doctor
        checks.append({"check": "catalog_size", "ok": False, "detail": repr(exc)})
    data["checks"] = checks
    data["ok"] = all(c["ok"] for c in checks)
    data["offline"] = bool(args.offline)
    data["summary"] = dict(data["summary"], checks=len(checks),
                           checks_failed=sum(1 for c in checks if not c["ok"]))
    failed = [c["check"] for c in checks if not c["ok"]]
    if failed:
        outcome = Outcome("doctor", ExitReason.FAILED,
                          f"{len(failed)} local invariant check(s) failed", causes=tuple(failed),
                          remedy="run from the project root, or pass --root", data=data)
    else:
        outcome = Outcome("doctor", message=outcome.message, causes=outcome.causes,
                          remedy=outcome.remedy, data=data)
    if _as_json(args):
        print(outcome.to_json())
        return outcome.exit_code
    # Backward-compatible default rendering: the same JSON document earlier versions printed,
    # extended with the blocked-work report.
    print(json.dumps({k: data[k] for k in ("offline", "ok", "checks", "blocked", "host", "summary")},
                     indent=2))
    if data["blocked"]:
        # One line on stderr so a `| jq` pipeline over the document above still works.
        print(f"{len(data['blocked'])} item(s) blocked: "
              f"{', '.join(i['item'] for i in data['blocked'])} — each with its cause and remedy "
              f"under .blocked", file=sys.stderr)
    return outcome.exit_code


def cmd_catalog_list(args: argparse.Namespace) -> int:
    entries = load_catalog(_root(args) / "manifests/repositories/catalog.json")
    if args.track:
        entries = [e for e in entries if e.track.value == args.track]
    for e in entries:
        print(f"{e.repo_id}\t{e.track.value}\t{e.observed_license}\texecutable={str(e.executable).lower()}")
    return EXIT_OK


def cmd_schema_validate(args: argparse.Namespace) -> int:
    root = _root(args)
    try:
        schema = load_schema(root / "schemas", args.schema)
    except FileNotFoundError:
        print(f"error: unknown schema {args.schema!r}", file=sys.stderr)
        return EXIT_USAGE
    errors = validate_file(Path(args.file), schema)
    print(json.dumps({"schema": args.schema, "file": args.file, "valid": not errors, "errors": errors}, indent=2))
    return EXIT_OK if not errors else EXIT_FAILED


def cmd_stage_status(args: argparse.Namespace) -> int:
    gate_path = _root(args) / "evidence" / args.stage / "gate.json"
    if not gate_path.exists():
        print(json.dumps({"stage": args.stage, "status": "NO_GATE", "next_stage_allowed": False}))
        return EXIT_FAILED
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    status = GateStatus(gate["status"])
    allowed = status is GateStatus.PASS and bool(gate.get("next_stage_allowed"))
    print(json.dumps({"stage": args.stage, "status": status.value, "next_stage_allowed": allowed}))
    return EXIT_OK if allowed else EXIT_FAILED


def _objective_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {"budget": args.budget, "max_cost_units": args.max_cost_units, "mode": args.mode,
            "datasets": tuple(args.dataset or ()), "policy_id": args.policy,
            "eval_protocol": args.eval_protocol, "safety_protocol": args.safety_protocol}


def cmd_plan(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(lambda: optimizer.plan(args.goal, require_runnable=args.require_runnable,
                                       model_traits=tuple(args.trait or ()),
                                       **_objective_kwargs(args)),
                args, "plan")


def cmd_integrate(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(lambda: optimizer.integrate(args.goal,
                                            model_traits=tuple(args.trait or ()),
                                            base_artifact_id=args.base,
                                            out=args.out,
                                            **_objective_kwargs(args)),
                args, "integrate")


def cmd_run(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(lambda: optimizer.run(args.goal, dry_run=not args.execute,
                                      fake_worker=args.fake_worker, steps=args.steps,
                                      step_seconds=args.step_seconds,
                                      fake_worker_mode=args.fake_worker_mode,
                                      timeout=args.timeout, out_dir=args.out,
                                      model_traits=tuple(args.trait or ()),
                                      **_objective_kwargs(args)),
                args, "run")


def cmd_status(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(optimizer.status, args, "status")


def cmd_report(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(lambda: optimizer.report(artifact_id=args.artifact, gate_decision=args.gate_decision,
                                         resources=args.resources, route_trace=args.route_trace,
                                         goals=tuple(args.goal or ()), out=args.out,
                                         budget=args.budget, mode=args.mode,
                                         policy_id=args.policy, eval_protocol=args.eval_protocol,
                                         safety_protocol=args.safety_protocol),
                args, "report", text_key="text")


def cmd_promote(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(lambda: optimizer.promote(candidate_id=args.candidate,
                                          gate_decision=args.gate_decision,
                                          approval=args.approval, approval_id=args.approval_id,
                                          expected_generation=args.expected_generation,
                                          dry_run=args.dry_run),
                args, "promote")


def cmd_rollback(args: argparse.Namespace) -> int:
    optimizer = _optimizer(args)
    return _sdk(lambda: optimizer.rollback(target_id=args.to, reason=args.reason,
                                           expected_generation=args.expected_generation,
                                           dry_run=args.dry_run),
                args, "rollback")


# --------------------------------------------------------------------------- parser


def _add_json(parser: argparse.ArgumentParser) -> None:
    """``--json`` works before or after the subcommand; SUPPRESS keeps the global value."""
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="print one machine-readable cli_outcome object on stdout")


def _add_registry_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", help="registry database (default: <root>/var/registry.db)")
    parser.add_argument("--cas", help="content-addressed store root (default: <root>/var/artifacts)")
    parser.add_argument("--pointer", default="active_model", help="active pointer name")
    parser.add_argument("--actor", default="operator", help="actor recorded in the audit chain")


def _add_objective_args(parser: argparse.ArgumentParser, *, goal_required: bool) -> None:
    parser.add_argument("--goal", action="append", required=goal_required,
                        help="reviewed objective goal; repeat for several")
    parser.add_argument("--budget", type=int, default=1, help="maximum number of candidates")
    parser.add_argument("--max-cost-units", type=float, default=None, help="cost ceiling in units")
    parser.add_argument("--mode", default="default", choices=["default", "research"],
                        help="default keeps one implementation per equivalence class")
    parser.add_argument("--dataset", action="append", help="dataset id; repeat for several")
    parser.add_argument("--policy", default="quality-safety-v1", help="acceptance policy id")
    parser.add_argument("--eval-protocol", default="pending-owner-decision-d-08",
                        help="evaluation protocol id (none is acquired yet; owner decision D-08)")
    parser.add_argument("--safety-protocol", default=None,
                        help="safety evaluation protocol id, required by safety-gated goals")
    parser.add_argument("--trait", action="append",
                        help="verified model trait, e.g. verified_base_lineage; repeat for several")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llmopt", description="Local-first LLM Optimizer (spec V2.0). Offline by default.",
        epilog="exit codes are a documented contract: run `llmopt contract` or read "
               "docs/operator/exit-codes.md",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".", help="project root (default: current directory)")
    p.add_argument("--json", action="store_true", default=False,
                   help="print one machine-readable cli_outcome object on stdout")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_text, epilog=_epilog(name),
                              formatter_class=argparse.RawDescriptionHelpFormatter)

    s = add("version", "print SDK and spec version")
    s.set_defaults(func=cmd_version)

    s = add("contract", "print the CLI compatibility contract and the exit-code table")
    _add_json(s)
    s.set_defaults(func=cmd_contract)

    s = add("doctor", "check local invariants and report what is blocked and why")
    s.add_argument("--offline", action="store_true", default=True,
                   help="offline mode (default; online doctor not implemented)")
    _add_json(s)
    s.set_defaults(func=cmd_doctor)

    cat = sub.add_parser("catalog", help="repository catalog operations")
    cat_sub = cat.add_subparsers(dest="catalog_command", required=True)
    s = cat_sub.add_parser("list", help="list catalog entries", epilog=_epilog("catalog list"),
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    s.add_argument("--track", choices=[t.value for t in Track])
    s.set_defaults(func=cmd_catalog_list)

    sch = sub.add_parser("schema", help="schema operations")
    sch_sub = sch.add_subparsers(dest="schema_command", required=True)
    s = sch_sub.add_parser("validate", help="validate a JSON file against a schema in schemas/",
                           epilog=_epilog("schema validate"),
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    s.add_argument("schema", help="schema name, e.g. job, result, work_order, gate, capability, catalog, policy, report")
    s.add_argument("file")
    s.set_defaults(func=cmd_schema_validate)

    st = sub.add_parser("stage", help="stage gate operations")
    st_sub = st.add_subparsers(dest="stage_command", required=True)
    s = st_sub.add_parser("status", help="show gate status for a stage", epilog=_epilog("stage status"),
                          formatter_class=argparse.RawDescriptionHelpFormatter)
    s.add_argument("--stage", required=True)
    s.set_defaults(func=cmd_stage_status)

    s = add("plan", "route an objective and explain every method's outcome (starts nothing)")
    _add_objective_args(s, goal_required=True)
    s.add_argument("--require-runnable", action="store_true",
                   help="exit non-zero when no method is runnable, naming the dominant blocker")
    _add_json(s)
    s.set_defaults(func=cmd_plan)

    s = add("integrate", "resolve every method to its vendor worker and interpreter, and show "
                         "the shared work a co-execution would reuse (starts nothing)")
    _add_objective_args(s, goal_required=True)
    s.add_argument("--base", help="base model artifact id the plan starts from")
    s.add_argument("--out", help="directory to write integration-plan.json into")
    _add_json(s)
    s.set_defaults(func=cmd_integrate)

    s = add("run", "dry-run a plan, or execute it under a supervised, cancellable worker")
    _add_objective_args(s, goal_required=True)
    s.add_argument("--dry-run", action="store_true", default=True,
                   help="explain what would run and start nothing (default)")
    s.add_argument("--execute", action="store_true",
                   help="actually start a worker; refuses unless a runnable method exists")
    s.add_argument("--fake-worker", action="store_true",
                   help="with --execute, run the stdlib fake worker instead of a capability "
                        "worker (offline self-test of supervision, timeout and cancellation)")
    s.add_argument("--fake-worker-mode", default="ok", choices=["ok", "fail", "oom"],
                   help="outcome the fake worker simulates")
    s.add_argument("--steps", type=int, default=3, help="fake worker steps")
    s.add_argument("--step-seconds", type=float, default=0.05, help="seconds per fake worker step")
    s.add_argument("--timeout", type=float, default=600.0,
                   help="seconds before the worker's process group is torn down")
    s.add_argument("--out", help="directory for run evidence")
    _add_registry_args(s)
    _add_json(s)
    s.set_defaults(func=cmd_run)

    s = add("status", "show the active pointer, artifact count and audit chain health")
    _add_registry_args(s)
    _add_json(s)
    s.set_defaults(func=cmd_status)

    s = add("report", "render lineage, skipped reasons, evaluation and resource evidence")
    _add_registry_args(s)
    s.add_argument("--artifact", help="artifact id to report on (default: the active pointer)")
    s.add_argument("--gate-decision", help="GateDecision JSON to include as evaluation evidence")
    s.add_argument("--resources", help="ResourceScheduler.usage_report() JSON")
    s.add_argument("--route-trace", help="route trace JSON (default: recompute from configs/)")
    s.add_argument("--out", help="write the report document to this path")
    s.add_argument("--goal", action="append",
                   help="goal used to recompute the route trace (default: evaluate)")
    s.add_argument("--budget", type=int, default=1, help="maximum number of candidates")
    s.add_argument("--mode", default="default", choices=["default", "research"])
    s.add_argument("--policy", default="quality-safety-v1", help="acceptance policy id")
    s.add_argument("--eval-protocol", default="pending-owner-decision-d-08")
    s.add_argument("--safety-protocol", default=None)
    _add_json(s)
    s.set_defaults(func=cmd_report)

    s = add("promote", "promote a candidate; refuses without a PASS gate and a bound approval")
    _add_registry_args(s)
    s.add_argument("--candidate", required=True, help="candidate artifact id")
    s.add_argument("--gate-decision", help="GateDecision JSON for this candidate")
    s.add_argument("--approval", help="approval record JSON bound to the decision digest")
    s.add_argument("--approval-id", help="approval id recorded in the registry")
    s.add_argument("--expected-generation", type=int, default=None,
                   help="pointer generation this promotion expects (compare-and-swap)")
    s.add_argument("--dry-run", action="store_true", help="check the preconditions and change nothing")
    _add_json(s)
    s.set_defaults(func=cmd_promote)

    s = add("rollback", "move the active pointer back to a previously active artifact")
    _add_registry_args(s)
    s.add_argument("--to", help="artifact id to restore (default: the previous one)")
    s.add_argument("--reason", required=True, help="why the rollback is happening (recorded)")
    s.add_argument("--expected-generation", type=int, default=None,
                   help="pointer generation this rollback expects (compare-and-swap)")
    s.add_argument("--dry-run", action="store_true", help="check the preconditions and change nothing")
    _add_json(s)
    s.set_defaults(func=cmd_rollback)
    return p


IMPLEMENTED_COMMANDS = ("version", "contract", "doctor", "catalog list", "schema validate",
                        "stage status", "plan", "integrate", "run", "status", "report", "promote",
                        "rollback")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with network_disabled():
        try:
            return int(args.func(args))
        except CliError as exc:  # a refusal that escaped a command body
            return _emit(Outcome.failure(str(args.command), exc), args)
        except KeyboardInterrupt:
            return _emit(Outcome(str(args.command), ExitReason.CANCELLED,
                                 "interrupted by the operator"), args)


if __name__ == "__main__":
    raise SystemExit(main())
