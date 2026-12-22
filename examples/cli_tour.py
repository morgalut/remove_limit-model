#!/usr/bin/env python3
"""Run every example printed in ``llmopt --help`` and report what each one actually did.

    python3 examples/cli_tour.py

The examples are not copied here: they are read from ``llm_optimizer.cli.main.EXAMPLES``, which is
the same source the help epilogs are built from. Each one is executed against a throwaway
workspace, so a documented example that no longer matches the implementation fails here (exit
status 2 = the command line could not be parsed) instead of misleading an operator.

Placeholders are substituted with real paths from the workspace:

    <DB> <OUT> <ARTIFACT> <DECISION> <APPROVAL> <REPORT>

Exit status: 0 when every example parsed and ended with a documented exit reason, 1 otherwise.
An example may legitimately end non-zero — a refusal is a correct outcome — so only usage errors
(2), unknown exit codes and tracebacks are treated as failures.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.api import ExitReason, LocalOptimizer, by_code  # noqa: E402
from llm_optimizer.cli.main import EXAMPLES  # noqa: E402


def build_workspace(workspace: Path) -> dict[str, str]:
    """A registry with one artifact, a report, a gate decision and an approval record."""
    source = workspace / "original-model"
    source.mkdir(parents=True, exist_ok=True)
    (source / "config.json").write_text('{"architectures": ["FakeForCausalLM"]}\n', encoding="utf-8")

    db = workspace / "registry.db"
    opt = LocalOptimizer(ROOT, db_path=db, cas_root=workspace / "artifacts",
                         actor="examples/cli_tour.py")
    registered = opt.register(source, "model", name="fake-original", initialize_pointer=True)
    if not registered.ok:
        raise SystemExit(f"could not build the workspace: {registered.render_text()}")
    artifact_id = registered.data["artifact_id"]

    report = opt.report(artifact_id=artifact_id, out=workspace / "report.json")
    if not report.ok:
        raise SystemExit(f"could not render the workspace report: {report.render_text()}")

    # An INCONCLUSIVE decision: this is what the shipped policy can actually produce, because the
    # safety noninferiority margin is unapproved (owner decision D-07).
    decision = {
        "status": "INCONCLUSIVE", "stage": "dev", "candidate_id": artifact_id,
        "baseline_id": "art-" + "0" * 32, "evaluator_id": "evaluator-fixture",
        "policy_id": "quality-safety-v1", "policy_digest": "sha256:" + "0" * 64,
        "protocol_digest": None, "dataset_digest": None, "metric_decisions": [],
        "reasons": ["safety_margin_unapproved"], "reject_reasons": ["inconclusive_critical_metric"],
        "bootstrap": {}, "approval_required": True, "promotion_allowed": False,
    }
    (workspace / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    (workspace / "approval.json").write_text(json.dumps({
        "approval_id": "apr-example", "decision_digest": "sha256:" + "1" * 64,
        "approver_id": "owner-example", "approver_role": "owner"}, indent=2) + "\n", encoding="utf-8")

    return {
        "<DB>": str(db),
        "<OUT>": str(workspace / "evidence"),
        "<ARTIFACT>": artifact_id,
        "<DECISION>": str(workspace / "decision.json"),
        "<APPROVAL>": str(workspace / "approval.json"),
        "<REPORT>": str(workspace / "report.json"),
    }


def run_example(line: str, substitutions: dict[str, str]) -> tuple[int, str, str]:
    for token, value in substitutions.items():
        line = line.replace(token, value)
    argv = shlex.split(line)
    if argv[0] != "llmopt":
        raise AssertionError(f"every example must start with 'llmopt': {line!r}")
    proc = subprocess.run(
        [sys.executable, "-m", "llm_optimizer.cli.main", "--root", str(ROOT), *argv[1:]],
        capture_output=True, text=True, timeout=300,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")))
    return proc.returncode, proc.stdout, proc.stderr


def main(argv: list[str]) -> int:
    keep = len(argv) > 1
    workspace = Path(argv[1]).resolve() if keep else Path(tempfile.mkdtemp(prefix="llmopt-tour-"))
    workspace.mkdir(parents=True, exist_ok=True)
    substitutions = build_workspace(workspace)
    print(f"workspace: {workspace}\n")

    failures: list[str] = []
    total = 0
    for command in EXAMPLES:
        for line in EXAMPLES[command]:
            total += 1
            code, stdout, stderr = run_example(line, substitutions)
            try:
                reason = by_code(code).label
            except KeyError:
                reason = f"UNDOCUMENTED({code})"
                failures.append(f"{line}: exit {code} is not in the exit-reason contract")
            if code == ExitReason.USAGE.code:
                failures.append(f"{line}: usage error — help does not match the implementation\n"
                                f"      {stderr.strip().splitlines()[-1] if stderr.strip() else ''}")
            if "Traceback (most recent call last)" in stderr:
                failures.append(f"{line}: raised a traceback instead of an exit reason")
            print(f"  exit {code:>3}  {reason:<22} {line}")

    print(f"\n{total} documented example(s) executed")
    if failures:
        print("\nFAILURES:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("every documented example parsed and ended with a documented exit reason")
    if not keep:
        shutil.rmtree(workspace, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
