"""Local, offline Python SDK for the LLM Optimizer (spec stage S12).

    from llm_optimizer.api import LocalOptimizer

    opt = LocalOptimizer(root=".")
    print(opt.doctor().render_text())
    plan = opt.plan(["improve_coding"])
    print(plan.exit_code, plan.data["summary"])

Every call returns an :class:`~llm_optimizer.api.results.Outcome` carrying a structured
:class:`~llm_optimizer.api.exit_reasons.ExitReason`; the ``llmopt`` CLI is a thin renderer over
exactly these calls, so the two cannot drift for shared commands. Nothing in this package performs
network access, installs anything, executes archive-only code or creates an approval. The SDK-only
``run_candidate`` method can dispatch an independently enabled TRL/PEFT worker subprocess.
"""

from __future__ import annotations

from .exit_reasons import CliError, ExitReason, by_code, exit_reason_table
from .reporting import build_report, gate_decision_from_dict, render_text, validate_report
from .results import Outcome
from .session import (
    FAKE_WORKER_MODES,
    PENDING_EVAL_PROTOCOL,
    PENDING_SAFETY_PROTOCOL,
    LocalOptimizer,
    environment,
)

__all__ = [
    "CliError",
    "ExitReason",
    "FAKE_WORKER_MODES",
    "LocalOptimizer",
    "Outcome",
    "PENDING_EVAL_PROTOCOL",
    "PENDING_SAFETY_PROTOCOL",
    "build_report",
    "by_code",
    "environment",
    "exit_reason_table",
    "gate_decision_from_dict",
    "render_text",
    "validate_report",
]
