"""Code scorer: runs a candidate Python solution against hidden tests in the sandbox."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..sandbox import SandboxLimits, run_python_sandboxed
from .base import ScoreOutcome, UnsupportedTask

_PASS_MARKER = "__S07_ALL_TESTS_PASSED__"


class CodeExecutionScorer:
    """pass@1 for a single sample: 1.0 iff the program exits 0 and prints the pass marker.

    Task fields: ``tests`` (Python source with asserts), optional ``language`` ("python" only).
    The test source is appended after the candidate source; tests are never shown to the model.
    A passing test suite does not prove complete correctness (spec section 12).
    """

    scorer_id = "code_execution"
    fixture_only = False

    def __init__(self, limits: SandboxLimits | None = None) -> None:
        self.limits = limits or SandboxLimits()

    def score(self, task: Mapping[str, Any], output: str) -> ScoreOutcome:
        if task.get("language", "python") != "python":
            raise UnsupportedTask(f"language {task.get('language')!r} not supported by the code sandbox")
        tests = task.get("tests")
        if not isinstance(tests, str) or not tests.strip():
            raise UnsupportedTask("code task requires non-empty 'tests'")
        program = f"{output}\n\n# --- hidden tests ---\n{tests}\nprint({_PASS_MARKER!r})\n"
        res = run_python_sandboxed(program, limits=self.limits)
        passed = res.returncode == 0 and not res.timed_out and _PASS_MARKER in res.stdout
        details = res.to_dict()
        return ScoreOutcome(1.0 if passed else 0.0, details=details)
