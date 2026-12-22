"""Structured exit reasons for the SDK and the ``llmopt`` CLI (spec stage S12).

An operator must be able to tell *why* something stopped from the exit code alone, so the set
is small, closed and stable: it is part of the CLI compatibility contract. Every reason carries

* ``code``        the process exit status (stable; never reused for a different meaning),
* ``reason_code`` the matching :class:`llm_optimizer.domain.errors.ReasonCode`, or ``None``,
* ``summary``     one line an operator can act on.

``reason_code`` is ``None`` for the reasons that have no equivalent in the *worker* error
taxonomy (usage, invalid config, approval/gate missing, policy refusal, nothing runnable,
not found). ``ReasonCode`` is pinned by ``schemas/worker_result.json`` and by the S07/S08
tests, so S12 does not extend it; see ``docs/stages/S12/implementation.md`` finding F-1.

Exit codes 126, 127 and 128+n are left to the shell and are never used here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..domain.errors import ReasonCode

# Codes a POSIX shell reserves for "command not executable" / "not found" / "killed by signal".
_SHELL_RESERVED = frozenset({126, 127}) | frozenset(range(128, 256))


@dataclass(frozen=True)
class _Reason:
    code: int
    reason_code: ReasonCode | None
    summary: str


class ExitReason(Enum):
    """The closed set of ways an ``llmopt`` command can end."""

    OK = _Reason(0, ReasonCode.OK, "the command completed")
    FAILED = _Reason(1, ReasonCode.FAILED_TEST, "a check the command performs did not hold")
    USAGE = _Reason(2, None, "the command line could not be parsed, or an argument is unknown")
    INVALID_CONFIG = _Reason(3, None, "a config, policy or evidence file is missing, unreadable or invalid")
    UNSUPPORTED_OBJECTIVE = _Reason(
        4, ReasonCode.UNSUPPORTED_MODEL, "the requested goal or model is not a reviewed, supported one")
    LICENSE_BLOCKED = _Reason(5, ReasonCode.LICENSE_BLOCKED, "a licence decision is missing or not approved")
    OFFLINE_MISSING_DEP = _Reason(
        6, ReasonCode.OFFLINE_MISSING_DEP, "a local dependency is absent and offline mode never fetches it")
    APPROVAL_REQUIRED = _Reason(
        7, None, "a PASS gate decision and a human approval bound to it are required and were not found")
    INTEGRITY_ERROR = _Reason(8, ReasonCode.INTEGRITY_ERROR, "stored bytes do not match their recorded digest")
    NOT_FOUND = _Reason(9, None, "the artifact, pointer, trial or registry named does not exist locally")
    CANCELLED = _Reason(10, ReasonCode.CANCELLED, "the operator cancelled the run; the worker group was torn down")
    TIMEOUT = _Reason(11, ReasonCode.TIMEOUT, "the run exceeded its timeout and the worker group was torn down")
    OOM = _Reason(12, ReasonCode.OOM, "the run ran out of device or host memory")
    POLICY_REFUSED = _Reason(13, None, "the request is refused by policy and no option makes it run")
    NOTHING_RUNNABLE = _Reason(14, None, "the plan is valid but no method is runnable on this host today")

    @property
    def code(self) -> int:
        return self.value.code

    @property
    def reason_code(self) -> ReasonCode | None:
        return self.value.reason_code

    @property
    def summary(self) -> str:
        return self.value.summary

    @property
    def retryable(self) -> bool:
        """Only the transient worker reasons may be retried unchanged (spec section 08)."""
        return self.value.reason_code in (ReasonCode.OOM, ReasonCode.TIMEOUT)

    @property
    def label(self) -> str:
        return self.name.lower()

    def to_dict(self) -> dict[str, Any]:
        rc = self.value.reason_code
        return {"exit_reason": self.label, "exit_code": self.code,
                "reason_code": rc.value if rc is not None else None,
                "retryable": self.retryable, "summary": self.summary}


def exit_reason_table() -> list[dict[str, Any]]:
    """The documented exit-code contract, lowest code first."""
    return [r.to_dict() for r in sorted(ExitReason, key=lambda r: r.code)]


def by_code(code: int) -> ExitReason:
    for reason in ExitReason:
        if reason.code == code:
            return reason
    raise KeyError(f"no exit reason uses code {code}")


def _assert_contract() -> None:
    codes = [r.code for r in ExitReason]
    if len(set(codes)) != len(codes):
        raise AssertionError("exit codes must be unique")
    clash = sorted(set(codes) & _SHELL_RESERVED)
    if clash:
        raise AssertionError(f"exit codes {clash} are reserved by the shell")


_assert_contract()


class CliError(Exception):
    """An operational outcome that stops a command, with the reason an operator needs.

    This is never used for a programming error: those keep raising and are reported with a
    traceback so they are not mistaken for an expected refusal.
    """

    def __init__(self, reason: ExitReason, message: str, *, causes: object = (),
                 remedy: str = "", data: object = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message
        self.causes: tuple[str, ...] = tuple(causes) if not isinstance(causes, str) else (causes,)
        self.remedy = remedy
        self.data: dict[str, Any] = dict(data) if isinstance(data, dict) else {}
