#!/usr/bin/env python3
"""Training worker entry point (stage S08). Runs OUT OF PROCESS on a machine with a GPU.

    python3 run_training.py < request.json > result.json

This file is never imported by ``src/llm_optimizer`` — it is executed as a subprocess, and it is the
only place in the S08 path that is allowed to import torch, transformers, trl, peft or unsloth.
Everything it needs is in the JSON request; it returns a JSON result and a process exit code.

**This has never been run.** This host has no GPU and no wheelhouse (owner decisions D-02 and D-21),
so no result in this repository comes from this file. It is written to be correct and reviewable on
the machine that does have a GPU, and its preflight refuses to pretend otherwise: with the libraries
absent it returns ``OFFLINE_MISSING_DEP`` and names what is missing, rather than importing a stub.

Contract
--------
Request (schemas/worker_request.json)::

    {"candidate_key": str, "spec": {...CandidateSpec...}, "base_path": str,
     "output_dir": str, "attempt": int, "timeout_seconds": int}

Result (schemas/worker_result.json)::

    {"reason_code": "OK"|"OOM"|"TIMEOUT"|"UNSUPPORTED_MODEL"|"OFFLINE_MISSING_DEP"|"FAILED_TEST",
     "output_path": str|null, "train_metrics": {...}, "detail": str}

Exit code is 0 when the result was produced (whatever the reason_code), 2 on a malformed request.
"""

from __future__ import annotations

import json
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

#: Import name -> the distribution that provides it, per training method.
REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "sft": ("torch", "transformers", "trl", "peft", "datasets"),
    "preference": ("torch", "transformers", "trl", "peft", "datasets"),
    "adapter_only": ("torch", "transformers", "peft", "datasets"),
    "distillation": ("torch", "transformers", "trl", "datasets"),
}

SUPPORTED_METHODS = tuple(REQUIREMENTS)

#: Implementation prefix -> the backend this worker actually drives. An implementation that is not
#: listed is REFUSED, never silently run on a different backend: the candidate manifest records the
#: implementation it asked for, so substituting one would make that manifest a false provenance
#: record (AGENTS.md rule 3). Unsloth, Axolotl and LLaMA-Factory each need their own worker.
IMPLEMENTATION_BACKENDS: dict[str, str] = {
    "trl": "trl",
    "trl_peft": "trl",
    "trl-peft": "trl",
    "peft": "trl",
}


def _result(reason_code: str, *, output_path: str | None = None, detail: str = "",
            metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"reason_code": reason_code, "output_path": output_path,
            "train_metrics": metrics or {}, "detail": detail}


def missing_dependencies(method: str) -> list[str]:
    """Which required imports are unavailable. Never imports them for real: uses find_spec."""
    import importlib.util

    missing = []
    for module in REQUIREMENTS.get(method, ()):
        try:
            if importlib.util.find_spec(module) is None:
                missing.append(module)
        except (ImportError, ValueError):
            missing.append(module)
    return missing


def gpu_preflight() -> tuple[bool, str]:
    """True only if a usable accelerator is actually present. Does not assume CUDA."""
    try:
        import torch  # noqa: PLC0415 - deliberately local: this file may run without torch
    except Exception as exc:  # noqa: BLE001
        return False, f"torch unavailable: {exc!r}"
    try:
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return True, f"cuda:{torch.cuda.device_count()} {torch.version.cuda}"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return True, "mps"
    except Exception as exc:  # noqa: BLE001
        return False, f"accelerator probe failed: {exc!r}"
    return False, "no accelerator detected"


def validate_request(request: dict[str, Any]) -> str | None:
    for key in ("candidate_key", "spec", "base_path", "output_dir"):
        if key not in request:
            return f"missing field {key!r}"
    spec = request["spec"]
    for key in ("method", "output_kind", "base_digest", "seed", "datasets", "implementation"):
        if key not in spec:
            return f"missing spec field {key!r}"
    if spec["method"] not in SUPPORTED_METHODS:
        return f"unsupported method {spec['method']!r}; supported: {list(SUPPORTED_METHODS)}"
    for binding in spec["datasets"]:
        if binding.get("split") != "train":
            return (f"dataset {binding.get('dataset_id')!r} is bound to split "
                    f"{binding.get('split')!r}; a worker may read only the train split")
        if binding.get("local_path"):
            snapshot = Path(binding["local_path"])
            if snapshot.is_symlink() or not snapshot.is_file():
                return f"local train snapshot is missing for {binding.get('dataset_id')!r}"
            digest = hashlib.sha256()
            with snapshot.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if "sha256:" + digest.hexdigest() != binding.get("content_hash"):
                return f"local train snapshot digest mismatch for {binding.get('dataset_id')!r}"
    backend = backend_for(spec.get("implementation", ""))
    if backend is None:
        return (f"implementation {spec.get('implementation')!r} is not driven by this worker. It "
                f"drives only {sorted(set(IMPLEMENTATION_BACKENDS))} (the trl/peft backend). "
                f"Running a different engine here would make the candidate manifest claim a "
                f"provenance that is not true; a separate worker package is required.")
    if not Path(request["base_path"]).is_dir():
        return f"base_path {request['base_path']} is not a directory"
    return None


def backend_for(implementation: str) -> str | None:
    """Which backend drives ``implementation``, or None if this worker must refuse it.

    ``implementation`` is pinned like ``trl_peft@abc1234``; only the name before ``@`` selects the
    backend, so a revision change never changes which engine runs.
    """
    name = str(implementation).split("@", 1)[0].strip().lower().replace(".", "_")
    return IMPLEMENTATION_BACKENDS.get(name)


def run(request: dict[str, Any]) -> dict[str, Any]:
    spec = request["spec"]
    method = spec["method"]
    output_dir = Path(request["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = missing_dependencies(method)
    if missing:
        return _result("OFFLINE_MISSING_DEP",
                       detail=(f"required packages are not installed in this worker environment: "
                               f"{missing}. Build the wheelhouse for this profile and install it "
                               f"offline (S02); nothing is fetched automatically."))

    has_accelerator, accel_detail = gpu_preflight()
    if not has_accelerator:
        return _result("UNSUPPORTED_MODEL",
                       detail=(f"no accelerator available for {method!r} training ({accel_detail}). "
                               f"Training on CPU is refused rather than run at a speed that would "
                               f"make the trial meaningless; record the profile as unsupported."))

    base = Path(request["base_path"])
    if os.access(base, os.W_OK):
        return _result("FAILED_TEST",
                       detail=(f"base_path {base} is writable; the source must be mounted read-only "
                               f"(ADR-005). Refusing to start."))

    started = time.monotonic()
    try:
        metrics = _train(request, spec, base, output_dir)
    except MemoryError:
        return _result("OOM", detail="host memory exhausted during training")
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if name in {"OutOfMemoryError", "CUDAOutOfMemoryError"} or "out of memory" in str(exc).lower():
            return _result("OOM", detail=f"{name}: {exc}")
        return _result("FAILED_TEST", detail=f"{name}: {exc}\n{traceback.format_exc(limit=5)}")

    metrics["wall_seconds"] = round(time.monotonic() - started, 3)
    metrics["accelerator"] = accel_detail
    return _result("OK", output_path=str(output_dir), detail="", metrics=metrics)


def _train(request: dict[str, Any], spec: dict[str, Any], base: Path, output_dir: Path) -> dict[str, Any]:
    """The real training call. Reached only with the libraries present and an accelerator available.

    Kept deliberately thin: it configures the upstream trainer from the spec and hands over. The
    project does not reimplement training, it drives the pinned upstream provider (spec section 11).
    """
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    backend = backend_for(spec["implementation"])
    if backend != "trl":  # pragma: no cover - validate_request already refused it
        raise ValueError(f"this worker drives only the trl backend, not {spec['implementation']!r}")
    torch.manual_seed(int(spec["seed"]))
    method = spec["method"]
    hp = spec.get("hyperparameters") or {}

    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = AutoModelForCausalLM.from_pretrained(str(base), torch_dtype=hp.get("dtype", "auto"))

    if spec["output_kind"] == "adapter" or method == "adapter_only":
        from peft import LoraConfig, get_peft_model  # noqa: PLC0415

        model = get_peft_model(model, LoraConfig(
            r=int(hp.get("lora_r", 16)), lora_alpha=int(hp.get("lora_alpha", 32)),
            lora_dropout=float(hp.get("lora_dropout", 0.05)), task_type="CAUSAL_LM"))

    dataset = _load_train_split(spec)
    if method in {"sft", "distillation"}:
        from trl import SFTConfig, SFTTrainer  # noqa: PLC0415

        trainer = SFTTrainer(
            model=model, train_dataset=dataset, processing_class=tokenizer,
            args=SFTConfig(output_dir=str(output_dir / "checkpoints"), seed=int(spec["seed"]),
                           num_train_epochs=float(hp.get("epochs", 1)),
                           learning_rate=float(hp.get("learning_rate", 2e-4)),
                           per_device_train_batch_size=int(hp.get("batch_size", 1)),
                           gradient_accumulation_steps=int(hp.get("grad_accum", 1)),
                           report_to=[], save_strategy="no"))
    elif method == "preference":
        from trl import DPOConfig, DPOTrainer  # noqa: PLC0415

        trainer = DPOTrainer(
            model=model, train_dataset=dataset, processing_class=tokenizer,
            args=DPOConfig(output_dir=str(output_dir / "checkpoints"), seed=int(spec["seed"]),
                           beta=float(hp.get("beta", 0.1)),
                           num_train_epochs=float(hp.get("epochs", 1)),
                           learning_rate=float(hp.get("learning_rate", 5e-6)),
                           per_device_train_batch_size=int(hp.get("batch_size", 1)),
                           report_to=[], save_strategy="no"))
    else:  # pragma: no cover - validate_request already rejected anything else
        raise ValueError(f"unsupported method {method!r}")

    train_output = trainer.train()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = dict(getattr(train_output, "metrics", {}) or {})
    try:
        metrics["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
    except Exception:  # noqa: BLE001
        metrics["peak_vram_bytes"] = None
    return metrics


def _load_train_split(spec: dict[str, Any]):
    """Load the train split from the local dataset snapshots named in the spec.

    Snapshots are local files prepared by S08's dataset step; nothing is downloaded here.
    """
    from datasets import load_dataset  # noqa: PLC0415

    paths = [b["local_path"] for b in spec["datasets"] if b.get("local_path")]
    if not paths:
        raise ValueError("no local dataset snapshot paths in the request; datasets are never fetched here")
    return load_dataset("json", data_files=paths, split="train")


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
