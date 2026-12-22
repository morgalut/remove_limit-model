"""Computation job identity, cache classes and reuse rules (spec section 10, stage S05).

The semantic key is the persistent identity of a computation. It is the SHA-256 of the canonical
JSON of exactly eleven fields. Every field is required; ``None`` (JSON ``null``) is an explicit
value, and a missing field is an error. Python's ``hash()`` is never used.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from .canonical import canonical_json, digest_of, is_digest
from .errors import DomainError, InvariantViolation, PolicyViolation, ReasonCode

# Exactly the field set of the spec section 10 key, in the spec's order.
SEMANTIC_KEY_FIELDS: tuple[str, ...] = (
    "operation",
    "implementation",
    "runtime",
    "inputs",
    "config",
    "schema",
    "seed",
    "policy",
    "evaluation_protocol",
    "authorization_scope",
    "hardware_semantics",
)


# --------------------------------------------------------------------------- immutable JSON values

def freeze_json(value: Any) -> Any:
    """Return a deep immutable copy of a JSON-like value (dict -> mappingproxy, list -> tuple)."""
    canonical_json(thaw_json(value))  # validates: string keys, finite floats, JSON types
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze_json(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON-serializable")


def thaw_json(value: Any) -> Any:
    """Inverse of :func:`freeze_json`: a plain dict/list structure for canonical JSON."""
    if isinstance(value, Mapping):
        return {k: thaw_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_json(v) for v in value]
    return value


# --------------------------------------------------------------------------- semantic key

def _optional_str(name: str, value: Any) -> None:
    if value is not None and (not isinstance(value, str) or not value):
        raise InvariantViolation(f"semantic key field {name!r} must be a non-empty string or null")


@dataclass(frozen=True)
class SemanticKeyFields:
    """The eleven fields of the canonical semantic key. All are required; ``None`` is explicit."""

    operation: str
    implementation: str | None
    runtime: str | None
    inputs: tuple[str, ...]
    config: Any
    schema: int | None
    seed: int | None
    policy: str | None
    evaluation_protocol: str | None
    authorization_scope: str | None
    hardware_semantics: Any

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or not self.operation:
            raise InvariantViolation("semantic key field 'operation' must be a non-empty string")
        for name in ("implementation", "runtime", "policy", "evaluation_protocol", "authorization_scope"):
            _optional_str(name, getattr(self, name))
        if isinstance(self.inputs, (str, bytes)) or not isinstance(self.inputs, (list, tuple)):
            raise InvariantViolation("semantic key field 'inputs' must be an ordered sequence of digests")
        inputs = tuple(self.inputs)
        for d in inputs:
            if not is_digest(d):
                raise InvariantViolation(f"semantic key input {d!r} is not a sha256 digest")
        object.__setattr__(self, "inputs", inputs)
        for name in ("schema", "seed"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
                raise InvariantViolation(f"semantic key field {name!r} must be a non-negative integer or null")
        object.__setattr__(self, "config", freeze_json(self.config))
        object.__setattr__(self, "hardware_semantics", freeze_json(self.hardware_semantics))

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "implementation": self.implementation,
            "runtime": self.runtime,
            "inputs": list(self.inputs),
            "config": thaw_json(self.config),
            "schema": self.schema,
            "seed": self.seed,
            "policy": self.policy,
            "evaluation_protocol": self.evaluation_protocol,
            "authorization_scope": self.authorization_scope,
            "hardware_semantics": thaw_json(self.hardware_semantics),
        }

    def key(self) -> str:
        """``sha256:<hex>`` of ``canonical_json`` of all eleven fields (spec section 10)."""
        return digest_of(self.to_dict())

    @classmethod
    def from_mapping(cls, fields: Mapping[str, Any]) -> "SemanticKeyFields":
        missing = [f for f in SEMANTIC_KEY_FIELDS if f not in fields]
        extra = sorted(set(fields) - set(SEMANTIC_KEY_FIELDS))
        if missing:
            raise InvariantViolation(f"semantic key fields missing (use explicit null): {missing}")
        if extra:
            raise InvariantViolation(f"unknown semantic key fields: {extra}")
        return cls(**{f: fields[f] for f in SEMANTIC_KEY_FIELDS})


def semantic_key(**fields: Any) -> str:
    """Compute the semantic key; every field of :data:`SEMANTIC_KEY_FIELDS` must be passed."""
    return SemanticKeyFields.from_mapping(fields).key()


# --------------------------------------------------------------------------- cache classes and reuse

class CacheClass(str, Enum):
    """Cache classes of spec section 10. ``OPERATIONAL`` is an S05 extension for control nodes
    (resource preflight, compatibility checks) that the spec table does not list."""

    MODEL_ARTIFACT = "model_artifact"
    PREPARED_DATASET = "prepared_dataset"
    TEACHER_OUTPUTS = "teacher_outputs"
    ACTIVATIONS = "activations"
    KV_PREFIX = "kv_prefix"
    EVALUATION = "evaluation"
    DELTA = "delta"
    OPERATIONAL = "operational"


class Determinism(str, Enum):
    DETERMINISTIC = "deterministic"
    STOCHASTIC = "stochastic"


class CacheScope(str, Enum):
    """Who may read a cached result. ``EVALUATOR`` results (holdout, sealed release evaluation)
    are private to the evaluator and are never exposed to the optimizer."""

    OPTIMIZER = "optimizer"
    EVALUATOR = "evaluator"

    @property
    def private(self) -> bool:
        return self is CacheScope.EVALUATOR


def scope_may_read(entry_scope: CacheScope, requester: CacheScope) -> bool:
    """Evaluator may read everything; optimizer may read only optimizer-scope entries."""
    return not entry_scope.private or requester is entry_scope


@dataclass(frozen=True)
class ReusePolicy:
    """Explicit, documented reuse policy. Required before a stochastic result may be reused."""

    allow_stochastic_reuse: bool = False
    rationale: str | None = None

    def __post_init__(self) -> None:
        if self.allow_stochastic_reuse and not (self.rationale and self.rationale.strip()):
            raise InvariantViolation("stochastic reuse requires a documented rationale")

    def to_dict(self) -> dict[str, Any]:
        return {"allow_stochastic_reuse": self.allow_stochastic_reuse, "rationale": self.rationale}


def reuse_decision(determinism: Determinism, seed: int | None, policy: ReusePolicy) -> tuple[bool, str]:
    """Spec section 10: deterministic ops may reuse a verified result; stochastic ops only with a
    fixed seed and an explicit reuse policy. Returns ``(reusable, reason)``."""
    if determinism is Determinism.DETERMINISTIC:
        return True, "deterministic"
    if seed is None:
        return False, "stochastic_without_fixed_seed"
    if not policy.allow_stochastic_reuse:
        return False, "stochastic_without_reuse_policy"
    return True, "stochastic_with_fixed_seed_and_reuse_policy"


# --------------------------------------------------------------------------- ledger states and errors

class LedgerStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    EVICTED = "evicted"
    CORRUPT = "corrupt"


class AttemptStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    EXPIRED = "expired"      # lease expired and was reclaimed by a newer token
    REJECTED = "rejected"    # stale commit refused by fencing


class CacheScopeViolation(PolicyViolation):
    """An optimizer-scope requester tried to read an evaluator-private (holdout) result."""


class StaleLeaseError(DomainError):
    """A worker whose fencing token is no longer current (or whose lease expired) tried to commit."""


class ArtifactIntegrityError(DomainError):
    """Stored bytes do not match their recorded digest."""


class ComputeFailed(DomainError):
    def __init__(self, key: str, reason: ReasonCode, detail: str = "") -> None:
        super().__init__(f"computation {key} failed: {reason.value} {detail}".rstrip())
        self.key = key
        self.reason = reason
        self.detail = detail
