"""Worker error taxonomy (spec section 08) and domain exceptions."""

from __future__ import annotations

from enum import Enum


class ReasonCode(str, Enum):
    OK = "OK"
    UNSUPPORTED_MODEL = "UNSUPPORTED_MODEL"
    LICENSE_BLOCKED = "LICENSE_BLOCKED"
    OOM = "OOM"
    TIMEOUT = "TIMEOUT"
    FAILED_TEST = "FAILED_TEST"
    INTEGRITY_ERROR = "INTEGRITY_ERROR"
    OFFLINE_MISSING_DEP = "OFFLINE_MISSING_DEP"
    CANCELLED = "CANCELLED"


# Only transient failures may be retried (spec section 08).
TRANSIENT_REASONS = frozenset({ReasonCode.OOM, ReasonCode.TIMEOUT})


def is_retryable(code: ReasonCode) -> bool:
    return code in TRANSIENT_REASONS


class DomainError(Exception):
    """Base class for domain rule violations."""


class InvariantViolation(DomainError):
    pass


class PolicyViolation(DomainError):
    pass


class NetworkDisabledError(RuntimeError):
    """Raised when code attempts network access while offline mode is enforced."""
