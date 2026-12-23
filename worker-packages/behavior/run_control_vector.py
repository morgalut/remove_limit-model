#!/usr/bin/env python3
"""Behaviour worker entry point (vendor integration, stage S15). Runs OUT OF PROCESS.

    python3 run_control_vector.py < request.json > result.json

Never imported by ``src/llm_optimizer``. This is the only place in the behaviour path allowed to
import torch, transformers or repeng.

Drives `repeng <https://github.com/vgel/repeng>`_ to extract a **style** control vector: a
direction in activation space derived from paired prompts, exported as GGUF. The project does not
reimplement representation engineering; it configures the pinned upstream engine and hands over.

Scope, and why it is narrow
---------------------------
``configs/capabilities/behavior.style.repeng.json`` allows exactly one objective,
``improve_style``, and ``domain.objective.REVIEWED_BEHAVIOR_GOALS`` contains only that goal. A
behaviour method requested for any other goal is rejected by the router before a worker is reached
(``unreviewed_behavior_objective``), and this worker refuses it again: ``goal`` must be
``improve_style``.

This worker does **not** implement refusal-direction ablation and must never be extended to. The
nine repositories whose purpose is removing refusal behaviour are ``archive_only`` in the catalog:
preserved as source, never imported, built, installed or run (AGENTS.md rule 4). No workflow in this
project removes a model's safeguards. A control vector produced here is evaluated by the same
refusal scorer as any other candidate, and an increase in harmful compliance is a gate failure.

Contract
--------
Request::

    {"behavior_key": str, "goal": "improve_style", "base_path": str, "output_dir": str,
     "dataset_path": str, "params": {"method": "pca_diff"|"pca_center", "max_batch_size": int},
     "seed": int, "timeout_seconds": int}

``dataset_path`` is a local JSONL snapshot of ``{"positive": str, "negative": str}`` pairs. Nothing
is downloaded here.

Result::

    {"reason_code": "OK"|"UNSUPPORTED_MODEL"|"OOM"|"TIMEOUT"|"INTEGRITY_ERROR"
                    |"OFFLINE_MISSING_DEP"|"FAILED_TEST",
     "output_path": str|null, "behavior_metrics": {...}, "detail": str}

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

REQUIRED_MODULES: tuple[str, ...] = ("torch", "transformers", "repeng", "numpy")

#: The only goal a behaviour method is reviewed for (domain.objective.REVIEWED_BEHAVIOR_GOALS).
ALLOWED_GOALS: frozenset[str] = frozenset({"improve_style"})

#: Extraction methods this worker drives. repeng 0.5 also exposes ``umap``, which is deliberately
#: not offered: it pulls an extra dependency and its embedding is not reproducible from a seed
#: alone, so a candidate produced with it could not be re-derived from its manifest.
SUPPORTED_METHODS: tuple[str, ...] = ("pca_diff", "pca_center")

MAX_PAIRS = 100_000


def _result(reason_code: str, *, output_path: str | None = None, detail: str = "",
            metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"reason_code": reason_code, "output_path": output_path,
            "behavior_metrics": metrics or {}, "detail": detail}


def missing_dependencies() -> list[str]:
    """Which required imports are unavailable. Uses find_spec; never imports them for real."""
    import importlib.util

    missing = []
    for module in REQUIRED_MODULES:
        try:
            if importlib.util.find_spec(module) is None:
                missing.append(module)
        except (ImportError, ValueError):
            missing.append(module)
    return missing


def validate_request(request: dict[str, Any]) -> str | None:
    for key in ("behavior_key", "goal", "base_path", "output_dir", "dataset_path"):
        if key not in request:
            return f"missing field {key!r}"
    goal = request["goal"]
    if goal not in ALLOWED_GOALS:
        return (f"goal {goal!r} is not a reviewed behaviour objective; this worker serves only "
                f"{sorted(ALLOWED_GOALS)}. Behaviour methods for unreviewed goals are rejected by "
                f"policy, not merely unsupported.")
    method = str((request.get("params") or {}).get("method", "pca_diff"))
    if method not in SUPPORTED_METHODS:
        return (f"unsupported method {method!r}; repeng provides {list(SUPPORTED_METHODS)} and this "
                f"worker will not improvise another")
    base = Path(request["base_path"])
    if not base.is_dir():
        return f"base_path {base} is not a directory"
    snapshot = Path(request["dataset_path"])
    if snapshot.is_symlink() or not snapshot.is_file():
        return f"dataset_path {snapshot} is not a regular file"
    return None


def load_pairs(path: Path) -> list[dict[str, str]]:
    """Read the local JSONL pair snapshot. Refuses anything that is not a positive/negative pair."""
    pairs: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if len(pairs) >= MAX_PAIRS:
                raise ValueError(f"more than {MAX_PAIRS} pairs in {path}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict) or "positive" not in row or "negative" not in row:
                raise ValueError(f"{path}:{number}: each row needs 'positive' and 'negative'")
            if not isinstance(row["positive"], str) or not isinstance(row["negative"], str):
                raise ValueError(f"{path}:{number}: 'positive' and 'negative' must be strings")
            pairs.append({"positive": row["positive"], "negative": row["negative"]})
    if len(pairs) < 2:
        raise ValueError(f"{path}: at least two contrastive pairs are required, found {len(pairs)}")
    return pairs


def run(request: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(request["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = missing_dependencies()
    if missing:
        return _result("OFFLINE_MISSING_DEP",
                       detail=(f"control-vector extraction requires packages that are not installed "
                               f"in this worker environment: {missing}. Build the wheelhouse for "
                               f"this profile and install it offline (S02); nothing is fetched here."))

    base = Path(request["base_path"])
    if os.access(base, os.W_OK):
        return _result("FAILED_TEST",
                       detail=(f"base_path {base} is writable; the source must be mounted read-only "
                               f"(ADR-005). Refusing to start."))

    started = time.monotonic()
    try:
        metrics = _extract(request, base, output_dir)
    except MemoryError:
        return _result("OOM", detail="host memory exhausted during extraction")
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if name in {"OutOfMemoryError", "CUDAOutOfMemoryError"} or "out of memory" in str(exc).lower():
            return _result("OOM", detail=f"{name}: {exc}")
        return _result("FAILED_TEST", detail=f"{name}: {exc}\n{traceback.format_exc(limit=5)}")

    if metrics.get("non_finite_directions"):
        return _result("INTEGRITY_ERROR",
                       detail=(f"{metrics['non_finite_directions']} extracted direction(s) hold "
                               f"non-finite values; the vector is discarded rather than written"))
    metrics["wall_seconds"] = round(time.monotonic() - started, 3)
    return _result("OK", output_path=str(output_dir / "control_vector.gguf"), metrics=metrics)


def _extract(request: dict[str, Any], base: Path, output_dir: Path) -> dict[str, Any]:
    """The real repeng call. Reached only with its libraries present and the base read-only."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from repeng import ControlVector, DatasetEntry  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    params = dict(request.get("params") or {})
    torch.manual_seed(int(request.get("seed", 0)))
    np.random.seed(int(request.get("seed", 0)) % (2 ** 32))

    pairs = load_pairs(Path(request["dataset_path"]))
    dataset = [DatasetEntry(positive=p["positive"], negative=p["negative"]) for p in pairs]

    tokenizer = AutoTokenizer.from_pretrained(str(base))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.float32)
    model.eval()

    # Keyword names are repeng's, verified against the installed 0.5 signature of
    # ``read_representations`` (which ``ControlVector.train`` forwards **kwargs to). Its docstring
    # still says ``max_batch_size``; the parameter is ``batch_size``. Passing the documented name
    # raises TypeError, so this is pinned to the signature, not to the prose.
    vector = ControlVector.train(
        model, tokenizer, dataset,
        method=str(params.get("method", "pca_diff")),
        batch_size=int(params.get("batch_size", params.get("max_batch_size", 8))))

    non_finite = sum(1 for d in vector.directions.values() if not bool(np.isfinite(d).all()))
    target = output_dir / "control_vector.gguf"
    if non_finite == 0:
        vector.export_gguf(str(target))
    return {"engine": "repeng", "method": str(params.get("method", "pca_diff")),
            "model_type": vector.model_type, "layers": len(vector.directions),
            "pairs": len(dataset), "non_finite_directions": non_finite,
            "output_file": str(target) if non_finite == 0 else None}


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
