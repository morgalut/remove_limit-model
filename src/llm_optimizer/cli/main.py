"""``llmopt`` command-line entry point.

Only implemented commands are registered (spec S12 gate: no advertised unimplemented command).
Every command here is offline; none fetches, installs or executes vendored code.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

from .. import SPEC_REVISION, __version__
from ..domain.artifacts import GateStatus, Track
from ..domain.catalog import EXPECTED_CATALOG_SIZE, load_catalog
from ..infrastructure.schema_validation import load_schema, validate_file
from ..infrastructure.security.offline import network_disabled

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2

FORBIDDEN_IN_CORE = ("torch", "transformers")


def _root(args: argparse.Namespace) -> Path:
    return Path(args.root).resolve()


def cmd_version(args: argparse.Namespace) -> int:
    print(json.dumps({"llm_optimizer": __version__, "spec_revision": SPEC_REVISION}))
    return EXIT_OK


def cmd_doctor(args: argparse.Namespace) -> int:
    root = _root(args)
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": ok, "detail": detail})

    check("python>=3.12", sys.version_info >= (3, 12), platform.python_version())
    loaded = [m for m in FORBIDDEN_IN_CORE if m in sys.modules]
    check("core_has_no_heavy_imports", not loaded, ",".join(loaded))
    for rel in ("schemas", "configs/policies", "manifests/repositories/catalog.json", "AGENTS.md"):
        check(f"exists:{rel}", (root / rel).exists())
    try:
        entries = load_catalog(root / "manifests/repositories/catalog.json")
        check("catalog_size", len(entries) == EXPECTED_CATALOG_SIZE, str(len(entries)))
        bad = [e.repo_id for e in entries if e.track is Track.ARCHIVE_ONLY and e.executable]
        check("archive_only_not_executable", not bad, ",".join(bad))
    except Exception as exc:  # report, never crash doctor
        check("catalog_load", False, repr(exc))
    ok = all(c["ok"] for c in checks)
    print(json.dumps({"offline": args.offline, "ok": ok, "checks": checks}, indent=2))
    return EXIT_OK if ok else EXIT_FAILED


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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmopt", description="Local-first LLM Optimizer (spec V2.0). Offline by default.")
    p.add_argument("--root", default=".", help="project root (default: current directory)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("version", help="print SDK and spec version")
    s.set_defaults(func=cmd_version)

    s = sub.add_parser("doctor", help="check local environment and project invariants")
    s.add_argument("--offline", action="store_true", default=True, help="offline mode (default; online doctor not implemented)")
    s.set_defaults(func=cmd_doctor)

    cat = sub.add_parser("catalog", help="repository catalog operations")
    cat_sub = cat.add_subparsers(dest="catalog_command", required=True)
    s = cat_sub.add_parser("list", help="list catalog entries")
    s.add_argument("--track", choices=[t.value for t in Track])
    s.set_defaults(func=cmd_catalog_list)

    sch = sub.add_parser("schema", help="schema operations")
    sch_sub = sch.add_subparsers(dest="schema_command", required=True)
    s = sch_sub.add_parser("validate", help="validate a JSON file against a schema in schemas/")
    s.add_argument("schema", help="schema name, e.g. job, result, work_order, gate, capability, catalog, policy")
    s.add_argument("file")
    s.set_defaults(func=cmd_schema_validate)

    st = sub.add_parser("stage", help="stage gate operations")
    st_sub = st.add_subparsers(dest="stage_command", required=True)
    s = st_sub.add_parser("status", help="show gate status for a stage")
    s.add_argument("--stage", required=True)
    s.set_defaults(func=cmd_stage_status)
    return p


IMPLEMENTED_COMMANDS = ("version", "doctor", "catalog list", "schema validate", "stage status")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with network_disabled():
        return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
