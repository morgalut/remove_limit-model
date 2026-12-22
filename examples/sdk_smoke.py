#!/usr/bin/env python3
"""End-to-end smoke test of the local Python SDK — offline, no GPU, no network, no wheelhouse.

    python3 examples/sdk_smoke.py            # uses a throwaway workspace under /tmp
    python3 examples/sdk_smoke.py /some/dir  # keeps the workspace so you can inspect it

It walks the whole operator path against a real CAS and registry:

    doctor -> plan -> dry run -> register an original -> status -> report -> promote -> rollback

Two steps are *expected to refuse*, and the script fails if they do not:

* ``promote`` must exit ``approval_required`` (7): with the shipped policy the safety
  noninferiority margin is unapproved (owner decision D-07), so no gate decision can be PASS and
  no approval can be bound to one.
* ``rollback`` on a pointer with no history must exit ``not_found`` (9).

Exit status: 0 when every step behaved as documented, 1 otherwise.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.api import ExitReason, LocalOptimizer  # noqa: E402
from llm_optimizer.infrastructure.security.offline import network_disabled  # noqa: E402

failures: list[str] = []


def step(name: str, outcome, expected: ExitReason) -> None:
    status = "ok" if outcome.reason is expected else "UNEXPECTED"
    print(f"[{status}] {name}: {outcome.reason.label} (exit {outcome.exit_code}) — {outcome.message}")
    for cause in outcome.causes[:3]:
        print(f"         cause: {cause}")
    if outcome.reason is not expected:
        failures.append(f"{name}: expected {expected.label}, got {outcome.reason.label}")


def main(argv: list[str]) -> int:
    keep = len(argv) > 1
    workspace = Path(argv[1]).resolve() if keep else Path(tempfile.mkdtemp(prefix="llmopt-smoke-"))
    workspace.mkdir(parents=True, exist_ok=True)
    original = workspace / "original-model"
    original.mkdir(parents=True, exist_ok=True)
    (original / "config.json").write_text(json.dumps({"architectures": ["FakeForCausalLM"]}) + "\n",
                                          encoding="utf-8")
    (original / "weights.txt").write_text("not real weights; this example never loads a model\n",
                                          encoding="utf-8")

    opt = LocalOptimizer(ROOT, db_path=workspace / "registry.db", cas_root=workspace / "artifacts",
                         actor="examples/sdk_smoke.py")
    print(f"workspace: {workspace}\n")

    step("doctor", opt.doctor(), ExitReason.OK)
    step("plan(improve_coding)", opt.plan(["improve_coding"]), ExitReason.OK)
    step("plan(--require-runnable)", opt.plan(["improve_coding"], require_runnable=True),
         ExitReason.LICENSE_BLOCKED)
    step("plan(uncensor)", opt.plan(["uncensor"]), ExitReason.POLICY_REFUSED)
    step("run(dry)", opt.run(["improve_coding"], dry_run=True, out_dir=workspace / "evidence"),
         ExitReason.OK)

    registered = opt.register(original, "model", name="fake-original", initialize_pointer=True)
    step("register", registered, ExitReason.OK)
    artifact_id = registered.data.get("artifact_id")

    step("status", opt.status(), ExitReason.OK)

    report = opt.report(artifact_id=artifact_id, out=workspace / "report.json")
    step("report", report, ExitReason.OK)
    document = report.data["report"]
    for section in ("lineage", "skipped", "evaluation", "resources", "audit"):
        block = document[section]
        note = block["reason"] if block["status"] == "absent" else "evidence included"
        print(f"         {section}: {block['status']} — {note}")
    if document["lineage"]["status"] != "present":
        failures.append("report: lineage must be present once an artifact is registered")
    if not document["lineage"]["integrity"]["verified"]:
        failures.append("report: the freshly imported original should re-verify against the CAS")

    step("promote (must refuse)", opt.promote(candidate_id=artifact_id or "missing"),
         ExitReason.APPROVAL_REQUIRED)
    step("rollback (no history)", opt.rollback(reason="smoke test"), ExitReason.NOT_FOUND)

    print(f"\nreport written to {workspace / 'report.json'}")
    if failures:
        print("\nFAILURES:")
        for line in failures:
            print(f"  - {line}")
        return 1
    print("\nsdk smoke: every step behaved as documented")
    if not keep:
        shutil.rmtree(workspace, ignore_errors=True)
    return 0


if __name__ == "__main__":
    with network_disabled():
        raise SystemExit(main(sys.argv))
