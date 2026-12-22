"""Canonical JSON and SHA-256 digests for persistent identity (spec section 10).

Never use Python's process-randomized ``hash()`` for persistent identity.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

DIGEST_PREFIX = "sha256:"


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically: sorted keys, no whitespace, UTF-8, no NaN/Inf."""

    def _check(v: Any) -> None:
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("non-finite float is not canonical")
        if isinstance(v, dict):
            for k, item in v.items():
                if not isinstance(k, str):
                    raise TypeError("canonical JSON object keys must be strings")
                _check(item)
        elif isinstance(v, (list, tuple)):
            for item in v:
                _check(item)

    _check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_of(value: Any) -> str:
    """Return ``sha256:<hex>`` of the canonical JSON of ``value``."""
    return DIGEST_PREFIX + sha256_hex(canonical_json(value).encode("utf-8"))


def is_digest(value: str) -> bool:
    if not isinstance(value, str) or not value.startswith(DIGEST_PREFIX):
        return False
    hexpart = value[len(DIGEST_PREFIX):]
    return len(hexpart) == 64 and all(c in "0123456789abcdef" for c in hexpart)
