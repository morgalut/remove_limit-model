#!/usr/bin/env python3
"""Explain, for one goal, what every known method would do and why it cannot run today.

    python3 examples/plan_and_explain.py                    # improve_coding
    python3 examples/plan_and_explain.py merge_compatible   # any reviewed goal

Reads only ``configs/`` and ``manifests/``; starts nothing and writes nothing. This is the
"explain decisions" half of stage S12: a plan is useful even when the answer is "nothing runs",
provided it says exactly what is in the way of each method.

Exit status: the plan's own exit code, so the script can be used in a shell pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.api import LocalOptimizer  # noqa: E402
from llm_optimizer.infrastructure.security.offline import network_disabled  # noqa: E402

GOAL_HELP = ("improve_coding", "improve_tool_use", "reduce_incorrect_agreement",
             "improve_truthfulness", "reduce_overrefusal_benign", "improve_style",
             "merge_compatible", "evaluate")


def main(argv: list[str]) -> int:
    goal = argv[1] if len(argv) > 1 else "improve_coding"
    safety = "pending-owner-decision-d-08-safety" if goal == "reduce_overrefusal_benign" else None
    opt = LocalOptimizer(ROOT)
    outcome = opt.plan([goal], budget=4, safety_protocol=safety)
    print(outcome.render_text())
    if not outcome.data.get("route_trace"):
        print(f"\nreviewed goals: {list(GOAL_HELP)}")
        return outcome.exit_code

    trace = outcome.data["route_trace"]
    print(f"\nobjective digest: {outcome.data['objective_digest']}")
    print(f"capability registry digest: {trace['registry_digest']}")
    print(f"profiles available on this host: {', '.join(trace['available_profiles']) or '(none)'}")
    print(f"\n{'outcome':<10} {'capability':<30} why")
    print("-" * 100)
    for entry in trace["entries"]:
        detail = entry["details"][0] if entry["details"] else entry["reason"]
        print(f"{entry['outcome']:<10} {entry['capability_id']:<30} {detail[:120]}")
    if trace["shared_operations"]:
        print("\nshared operations (computed once, reused by every consumer):")
        for op in trace["shared_operations"]:
            print(f"  {op['operation_id']}: {', '.join(op['consumers'])}")
    print(f"\nsummary: {trace['summary']}")
    return outcome.exit_code


if __name__ == "__main__":
    with network_disabled():
        raise SystemExit(main(sys.argv))
