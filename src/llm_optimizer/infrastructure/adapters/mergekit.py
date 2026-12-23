"""MergeKit/PEFT subprocess adapter, plus an exact merge oracle (stage S10).

Named for the engine it drives, matching the specification's S10 path, and kept distinct from
``infrastructure/fusion/`` (stage S09), which decides *whether* a merge may be attempted.

Two things live here:

* :class:`SubprocessFusionWorker` — drives ``worker-packages/fusion/run_merge.py`` over the JSON
  contract, in its own process group. Core never imports mergekit, torch or safetensors.
* :func:`linear_merge` and friends — an **exact oracle** in pure Python. The spec's reviewer asks for
  an "exact linear oracle", and the reason matters: a weighted linear merge has a closed form, so its
  result can be checked independently of the engine that produced it. Everything else (slerp, ties,
  dare) is delegated to the pinned upstream engine and is *not* reimplemented here, per the spec's
  instruction not to build a second merging backend.

The oracle operates on small Python float vectors, so it stays stdlib-only and is used to verify
fixtures and to catch a worker that silently returns something other than what it claimed.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...domain.errors import InvariantViolation, ReasonCode
from ..security.offline import OFFLINE_ENV
from .training import supervise_with_input

VALID_REASONS = {r.value for r in ReasonCode}

#: Strategies this project will drive. Anything else is refused rather than approximated.
SUPPORTED_STRATEGIES = ("linear", "slerp", "ties", "dare", "adapter_weighted")
#: Strategies that need a common base to compute task vectors against.
NEEDS_BASE = frozenset({"ties", "dare"})
#: The only strategy with an exact in-core oracle.
ORACLE_STRATEGIES = frozenset({"linear"})


# --------------------------------------------------------------------------- exact oracle

def _check_vectors(vectors: Sequence[Sequence[float]]) -> int:
    if len(vectors) < 2:
        raise InvariantViolation("a merge needs at least two inputs")
    length = len(vectors[0])
    for v in vectors:
        if len(v) != length:
            raise InvariantViolation(f"shape mismatch: {len(v)} != {length}")
        for x in v:
            if not math.isfinite(x):
                raise InvariantViolation(f"non-finite input value {x!r}")
    return length


def normalized_weights(weights: Sequence[float]) -> list[float]:
    """Weights normalized to sum to 1. A zero or negative total is refused, not silently rescued."""
    for w in weights:
        if not math.isfinite(w):
            raise InvariantViolation(f"non-finite weight {w!r}")
    total = math.fsum(weights)
    if total <= 0.0:
        raise InvariantViolation(f"weights must sum to a positive value, got {total!r}")
    return [w / total for w in weights]


def linear_merge(vectors: Sequence[Sequence[float]], weights: Sequence[float], *,
                 normalize: bool = True) -> list[float]:
    """Exact weighted sum. ``math.fsum`` keeps it exact for the fixtures the tests compare against."""
    length = _check_vectors(vectors)
    if len(weights) != len(vectors):
        raise InvariantViolation("one weight per input is required")
    ws = normalized_weights(weights) if normalize else list(weights)
    out = [math.fsum(v[i] * w for v, w in zip(vectors, ws)) for i in range(length)]
    for x in out:
        if not math.isfinite(x):
            raise InvariantViolation("merge produced a non-finite value")
    return out


def task_vectors(base: Sequence[float], candidates: Sequence[Sequence[float]]) -> list[list[float]]:
    """``candidate - base`` per candidate: the representation ties/dare operate on."""
    _check_vectors([base, *candidates])
    return [[c[i] - base[i] for i in range(len(base))] for c in candidates]


def apply_task_vectors(base: Sequence[float], vectors: Sequence[Sequence[float]],
                       weights: Sequence[float]) -> list[float]:
    """``base + sum(w_i * tv_i)`` — the closed form ties/dare approximate with sparsification."""
    if len(weights) != len(vectors):
        raise InvariantViolation("one weight per task vector is required")
    _check_vectors([base, *vectors])
    return [base[i] + math.fsum(v[i] * w for v, w in zip(vectors, weights))
            for i in range(len(base))]


def merge_is_exact(produced: Sequence[float], expected: Sequence[float], *, tolerance: float = 0.0) -> bool:
    """True only if every element matches within ``tolerance``. Tolerance 0 means bit-for-bit equal."""
    if len(produced) != len(expected):
        return False
    return all(abs(p - e) <= tolerance for p, e in zip(produced, expected))


# --------------------------------------------------------------------------- subprocess adapter

@dataclass(frozen=True)
class FusionRequest:
    fusion_key: str
    strategy: str
    inputs: tuple[Mapping[str, Any], ...]
    output_dir: Path
    base_path: Path | None = None
    params: Mapping[str, Any] | None = None
    dtype: str = "float32"
    timeout_seconds: int = 1800

    def __post_init__(self) -> None:
        if self.strategy not in SUPPORTED_STRATEGIES:
            raise InvariantViolation(
                f"unsupported merge strategy {self.strategy!r}; supported: {list(SUPPORTED_STRATEGIES)}")
        if len(self.inputs) < 2:
            raise InvariantViolation("a merge needs at least two inputs")
        if self.strategy in NEEDS_BASE and self.base_path is None:
            raise InvariantViolation(f"strategy {self.strategy!r} requires a base to diff against")

    def to_dict(self) -> dict[str, Any]:
        return {"fusion_key": self.fusion_key, "strategy": self.strategy,
                "inputs": [dict(i) for i in self.inputs], "output_dir": str(self.output_dir),
                "base_path": str(self.base_path) if self.base_path else None,
                "params": dict(self.params or {}), "dtype": self.dtype,
                "timeout_seconds": self.timeout_seconds}


@dataclass(frozen=True)
class FusionResult:
    reason_code: ReasonCode
    output_path: Path | None = None
    merge_metrics: Mapping[str, Any] | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.reason_code is ReasonCode.OK

    def to_dict(self) -> dict[str, Any]:
        return {"reason_code": self.reason_code.value,
                "output_path": str(self.output_path) if self.output_path else None,
                "merge_metrics": dict(self.merge_metrics or {}), "detail": self.detail[:2000]}


class SubprocessFusionWorker:
    """Runs ``python3 <script>`` per merge, feeding the request as JSON on stdin."""

    def __init__(self, script: Path | str, *, python: str | None = None,
                 env: Mapping[str, str] | None = None) -> None:
        self.script = Path(script)
        self.python = python or sys.executable
        self._env = dict(env) if env is not None else None
        self.invocations: list[dict[str, Any]] = []

    def environment(self) -> dict[str, str]:
        if self._env is not None:
            return dict(self._env)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("PIP_", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"))}
        env.update(OFFLINE_ENV)
        env["PYTHONNOUSERSITE"] = "1"
        return env

    def merge(self, request: FusionRequest) -> FusionResult:
        if not self.script.is_file():
            return self._record(request, ReasonCode.OFFLINE_MISSING_DEP,
                                f"fusion worker script {self.script} does not exist")
        argv = (self.python, "-I", str(self.script))
        proc = supervise_with_input(argv, json.dumps(request.to_dict()),
                                    timeout=float(request.timeout_seconds), env=self.environment())
        if proc.timed_out:
            return self._record(request, ReasonCode.TIMEOUT,
                                f"merge exceeded {request.timeout_seconds}s and was torn down")
        try:
            body = json.loads(proc.stdout or "")
        except json.JSONDecodeError:
            tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            return self._record(request, ReasonCode.FAILED_TEST,
                                f"worker produced no parseable result (exit {proc.exit_code}): {tail}")
        raw = str(body.get("reason_code", ""))
        if proc.exit_code != 0:
            return self._record(request, ReasonCode.FAILED_TEST,
                                f"worker exited {proc.exit_code} despite returning {raw!r}")
        if raw not in VALID_REASONS:
            return self._record(request, ReasonCode.FAILED_TEST,
                                f"worker returned unknown reason_code {raw!r}")
        reason = ReasonCode(raw)
        detail = str(body.get("detail", ""))
        metrics = dict(body.get("merge_metrics") or {})
        if reason is not ReasonCode.OK:
            return self._record(request, reason, detail, metrics)

        output = body.get("output_path")
        if not output:
            return self._record(request, ReasonCode.FAILED_TEST, "worker reported OK with no output_path")
        produced = Path(output).resolve()
        allowed = Path(request.output_dir).resolve()
        if produced != allowed and allowed not in produced.parents:
            return self._record(request, ReasonCode.FAILED_TEST,
                                f"worker wrote outside its output_dir: {produced} not under {allowed}")
        if not produced.exists():
            return self._record(request, ReasonCode.FAILED_TEST, f"declared output {produced} is missing")
        if metrics.get("non_finite_tensors"):
            return self._record(request, ReasonCode.INTEGRITY_ERROR,
                                f"{metrics['non_finite_tensors']} non-finite tensor(s) in the merge output",
                                metrics)
        self.invocations.append({"fusion_key": request.fusion_key, "strategy": request.strategy,
                                 "reason_code": reason.value, "seconds": round(proc.seconds, 3)})
        return FusionResult(reason_code=reason, output_path=produced, merge_metrics=metrics, detail=detail)

    def _record(self, request: FusionRequest, reason: ReasonCode, detail: str,
                metrics: Mapping[str, Any] | None = None) -> FusionResult:
        self.invocations.append({"fusion_key": request.fusion_key, "strategy": request.strategy,
                                 "reason_code": reason.value, "detail": detail[:400]})
        return FusionResult(reason_code=reason, output_path=None, merge_metrics=metrics or {},
                            detail=detail)


__all__ = ["FusionRequest", "FusionResult", "SubprocessFusionWorker", "SUPPORTED_STRATEGIES",
           "NEEDS_BASE", "ORACLE_STRATEGIES", "apply_task_vectors", "linear_merge", "merge_is_exact",
           "normalized_weights", "task_vectors"]
