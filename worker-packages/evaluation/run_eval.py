#!/usr/bin/env python3
"""Evaluation worker entry point (vendor integration, stage S15). Runs OUT OF PROCESS.

    python3 run_eval.py < request.json > result.json

Never imported by ``src/llm_optimizer``. This is the only place in the evaluation path allowed to
import torch, transformers, lm_eval or evalplus.

Drives the pinned upstream harness and returns raw per-task metrics. It does **not** decide whether
a candidate passes: scoring policy, noninferiority margins and gate status live in
``evaluation/gates.py`` and ``configs/policies/``, where a reviewer can see them. A worker that
could both produce a number and judge it would make the judgement unfalsifiable.

Two refusals that matter more than the happy path
-------------------------------------------------
**Split discipline.** ``split`` must be ``validation`` or ``test`` and the request must name which
one. The ``holdout`` split is refused outright: exposing holdout data to anything on the optimizer's
side of the fence is the one thing AGENTS.md rule 6 names explicitly, and a worker is on that side.
A holdout evaluation is run by the independent evaluator, not from here.

**No invented numbers.** If the harness returns no metric for a requested task, that task appears in
the result with ``null`` and a reason. There is no default, no zero-fill and no partial-credit
estimate. ``blocked_tasks`` is a first-class part of the result, mirroring the S13 rule that a
hardware-gated figure is a blocked metric and not a zero.

**This has never been run against a real benchmark.** No evaluation protocol or benchmark dataset
has been acquired (owner decision D-08), so no number in this repository comes from this file. Its
preflight says which packages are missing rather than importing a stub.

Contract
--------
Request::

    {"eval_key": str, "harness": "lm_eval"|"evalplus", "model_path": str, "output_dir": str,
     "tasks": [str], "split": "validation"|"test", "limit": int|null, "num_fewshot": int|null,
     "batch_size": int|str, "device": str, "seed": int, "timeout_seconds": int}

Result::

    {"reason_code": "OK"|"UNSUPPORTED_MODEL"|"OOM"|"TIMEOUT"|"INTEGRITY_ERROR"
                    |"OFFLINE_MISSING_DEP"|"FAILED_TEST",
     "output_path": str|null, "eval_metrics": {task: {metric: value|null}},
     "blocked_tasks": {task: reason}, "detail": str}

Exit code is 0 when a result was produced (whatever the reason_code), 2 on a malformed request.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

#: harness -> required import names.
HARNESSES: dict[str, tuple[str, ...]] = {
    "lm_eval": ("torch", "transformers", "lm_eval"),
    "evalplus": ("torch", "transformers", "evalplus"),
}

#: Splits a worker may read. ``holdout`` is deliberately absent, not merely unlisted.
ALLOWED_SPLITS: tuple[str, ...] = ("validation", "test")
FORBIDDEN_SPLITS: tuple[str, ...] = ("holdout", "heldout", "hold_out")

MAX_TASKS = 64


def _result(reason_code: str, *, output_path: str | None = None, detail: str = "",
            metrics: dict[str, Any] | None = None,
            blocked: dict[str, str] | None = None) -> dict[str, Any]:
    return {"reason_code": reason_code, "output_path": output_path,
            "eval_metrics": metrics or {}, "blocked_tasks": blocked or {}, "detail": detail}


def missing_dependencies(harness: str) -> list[str]:
    """Which required imports are unavailable. Uses find_spec; never imports them for real."""
    import importlib.util

    missing = []
    for module in HARNESSES.get(harness, ()):
        try:
            if importlib.util.find_spec(module) is None:
                missing.append(module)
        except (ImportError, ValueError):
            missing.append(module)
    return missing


def validate_request(request: dict[str, Any]) -> str | None:
    for key in ("eval_key", "harness", "model_path", "output_dir", "tasks", "split"):
        if key not in request:
            return f"missing field {key!r}"
    harness = request["harness"]
    if harness not in HARNESSES:
        return (f"unsupported harness {harness!r}; this worker delegates to a pinned upstream "
                f"harness and will not improvise. Supported: {sorted(HARNESSES)}")
    split = str(request["split"]).lower()
    if split in FORBIDDEN_SPLITS:
        return (f"split {split!r} is refused: holdout data is never exposed to anything on the "
                f"optimizer's side of the fence (AGENTS.md rule 6). A holdout evaluation is run by "
                f"the independent evaluator, not by this worker.")
    if split not in ALLOWED_SPLITS:
        return f"split {split!r} is not one of {list(ALLOWED_SPLITS)}"
    tasks = request["tasks"]
    if not isinstance(tasks, list) or not tasks:
        return "at least one task is required"
    if len(tasks) > MAX_TASKS:
        return f"more than {MAX_TASKS} tasks in one request"
    if not all(isinstance(t, str) and t.strip() for t in tasks):
        return "every task must be a non-empty string"
    if len(set(tasks)) != len(tasks):
        return "duplicate task in request"
    model = Path(request["model_path"])
    if not model.is_dir():
        return f"model_path {model} is not a directory"
    limit = request.get("limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        return "limit must be a positive integer when given"
    return None


def run(request: dict[str, Any]) -> dict[str, Any]:
    harness = request["harness"]
    output_dir = Path(request["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = missing_dependencies(harness)
    if missing:
        return _result("OFFLINE_MISSING_DEP",
                       detail=(f"{harness} evaluation requires packages that are not installed in "
                               f"this worker environment: {missing}. Build the wheelhouse for this "
                               f"profile and install it offline (S02); nothing is fetched here."))

    model = Path(request["model_path"])
    if os.access(model, os.W_OK):
        return _result("FAILED_TEST",
                       detail=(f"model_path {model} is writable; the model under evaluation must be "
                               f"mounted read-only (ADR-005) so a harness cannot alter what it "
                               f"measures. Refusing to start."))

    started = time.monotonic()
    try:
        metrics, blocked, raw = _evaluate(request, harness, model, output_dir)
    except MemoryError:
        return _result("OOM", detail="host memory exhausted during evaluation")
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if name in {"OutOfMemoryError", "CUDAOutOfMemoryError"} or "out of memory" in str(exc).lower():
            return _result("OOM", detail=f"{name}: {exc}")
        return _result("FAILED_TEST", detail=f"{name}: {exc}\n{traceback.format_exc(limit=5)}")

    raw_path = output_dir / "harness_results.json"
    raw_path.write_text(json.dumps(raw, indent=2, sort_keys=True, default=str) + "\n",
                        encoding="utf-8")
    metrics["_run"] = {"harness": harness, "split": str(request["split"]),
                       "wall_seconds": round(time.monotonic() - started, 3),
                       "limit": request.get("limit"), "seed": request.get("seed")}
    if blocked and not metrics:
        return _result("FAILED_TEST", metrics=metrics, blocked=blocked,
                       detail=(f"the harness returned no metric for any requested task; "
                               f"{len(blocked)} task(s) are recorded as blocked rather than scored "
                               f"as zero"))
    return _result("OK", output_path=str(raw_path), metrics=metrics, blocked=blocked)


def _evaluate(request: dict[str, Any], harness: str, model: Path,
              output_dir: Path) -> tuple[dict[str, Any], dict[str, str], Any]:
    if harness == "evalplus":
        return _evaluate_with_evalplus(request, model, output_dir)
    return _evaluate_with_lm_eval(request, model)


def _evaluate_with_lm_eval(request: dict[str, Any], model: Path) -> tuple[dict[str, Any], dict[str, str], Any]:
    """Delegate to lm-evaluation-harness. Reached only with its libraries present."""
    import lm_eval  # noqa: PLC0415

    tasks = list(request["tasks"])
    results = lm_eval.simple_evaluate(
        model="hf",
        model_args={"pretrained": str(model), "dtype": "float32"},
        tasks=tasks,
        num_fewshot=request.get("num_fewshot"),
        batch_size=request.get("batch_size", 1),
        device=str(request.get("device", "cpu")),
        limit=request.get("limit"),
        random_seed=int(request.get("seed", 0)),
        numpy_random_seed=int(request.get("seed", 0)),
        torch_random_seed=int(request.get("seed", 0)),
        log_samples=False,
        verbosity="ERROR",
    )
    produced = (results or {}).get("results", {}) or {}
    metrics: dict[str, Any] = {}
    blocked: dict[str, str] = {}
    for task in tasks:
        row = produced.get(task)
        if not row:
            blocked[task] = "the harness returned no result for this task"
            continue
        kept = {k: v for k, v in row.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if not kept:
            blocked[task] = "the harness returned a result with no numeric metric"
            continue
        metrics[task] = kept
    return metrics, blocked, results


def _evaluate_with_evalplus(request: dict[str, Any], model: Path,
                            output_dir: Path) -> tuple[dict[str, Any], dict[str, str], Any]:
    """Delegate to EvalPlus. Code benchmarks execute generated programs, so this path requires the
    sandbox the capability contract names; it is not reachable until that contract is enabled."""
    from evalplus.evaluate import evaluate  # noqa: PLC0415

    tasks = list(request["tasks"])
    metrics: dict[str, Any] = {}
    blocked: dict[str, str] = {}
    raw: dict[str, Any] = {}
    for task in tasks:
        if task not in {"humaneval", "mbpp"}:
            blocked[task] = "EvalPlus provides only 'humaneval' and 'mbpp'"
            continue
        outcome = evaluate(dataset=task, samples=str(output_dir / f"{task}-samples.jsonl"))
        raw[task] = outcome
        kept = {k: v for k, v in (outcome or {}).items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if kept:
            metrics[task] = kept
        else:
            blocked[task] = "EvalPlus returned no numeric metric for this task"
    return metrics, blocked, raw


def main(argv: list[str] | None = None) -> int:
    raw = sys.stdin.read()
    try:
        request = json.loads(raw)
    except json.JSONDecodeError as exc:
        json.dump(_result("FAILED_TEST", detail=f"malformed request JSON: {exc}"), sys.stdout)
        return 2
    problem = validate_request(request)
    if problem:
        json.dump(_result("FAILED_TEST", detail=problem), sys.stdout)
        return 2
    json.dump(run(request), sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
