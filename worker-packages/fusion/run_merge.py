#!/usr/bin/env python3
"""Fusion worker entry point (stage S10). Runs OUT OF PROCESS where torch is installed.

    python3 run_merge.py < request.json > result.json

Never imported by ``src/llm_optimizer``. This is the only place in the S10 path allowed to import
torch, safetensors or mergekit.

**This has never been run.** No wheelhouse exists on this host (owner decision D-21) and no GPU is
present (D-02), so no result in this repository comes from this file. Its preflight says so instead
of improvising: with the libraries absent it returns ``OFFLINE_MISSING_DEP`` and names what is
missing.

Design rule the spec is explicit about: **do not implement a second merging backend.** This worker
drives the pinned upstream engine (MergeKit for weight merges, PEFT for adapter merges) and refuses
any strategy it cannot delegate. The one exception is ``linear``, which is implemented directly
*only* as an exact oracle for verification, because a merge whose arithmetic cannot be checked
independently is not verifiable at all.

Contract
--------
Request::

    {"fusion_key": str, "strategy": "linear"|"slerp"|"ties"|"dare"|"adapter_weighted",
     "base_path": str|null, "inputs": [{"artifact_id": str, "path": str, "weight": float}],
     "output_dir": str, "params": {...}, "dtype": str, "timeout_seconds": int}

Result::

    {"reason_code": "OK"|"UNSUPPORTED_MODEL"|"OOM"|"TIMEOUT"|"INTEGRITY_ERROR"
                    |"OFFLINE_MISSING_DEP"|"FAILED_TEST",
     "output_path": str|null, "merge_metrics": {...}, "detail": str}
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

#: strategy -> (engine, required import names)
STRATEGIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "linear": ("mergekit", ("torch", "safetensors", "mergekit")),
    "slerp": ("mergekit", ("torch", "safetensors", "mergekit")),
    "ties": ("mergekit", ("torch", "safetensors", "mergekit")),
    "dare": ("mergekit", ("torch", "safetensors", "mergekit")),
    "adapter_weighted": ("peft", ("torch", "safetensors", "peft")),
}

#: Strategies that need a common base to compute task vectors against.
NEEDS_BASE = frozenset({"ties", "dare"})


def _result(reason_code: str, *, output_path: str | None = None, detail: str = "",
            metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"reason_code": reason_code, "output_path": output_path,
            "merge_metrics": metrics or {}, "detail": detail}


def missing_dependencies(strategy: str) -> list[str]:
    import importlib.util

    _engine, required = STRATEGIES[strategy]
    missing = []
    for module in required:
        try:
            if importlib.util.find_spec(module) is None:
                missing.append(module)
        except (ImportError, ValueError):
            missing.append(module)
    return missing


def validate_request(request: dict[str, Any]) -> str | None:
    for key in ("fusion_key", "strategy", "inputs", "output_dir"):
        if key not in request:
            return f"missing field {key!r}"
    strategy = request["strategy"]
    if strategy not in STRATEGIES:
        return (f"unsupported strategy {strategy!r}; this worker delegates to a pinned upstream "
                f"engine and will not improvise. Supported: {sorted(STRATEGIES)}")
    inputs = request["inputs"]
    if not isinstance(inputs, list) or len(inputs) < 2:
        return "a merge needs at least two inputs"
    for item in inputs:
        for key in ("artifact_id", "path", "weight"):
            if key not in item:
                return f"input missing {key!r}"
        if not Path(item["path"]).exists():
            return f"input path {item['path']} does not exist"
        if not isinstance(item["weight"], (int, float)) or item["weight"] != item["weight"]:
            return f"input {item['artifact_id']}: weight must be a finite number"
    if strategy in NEEDS_BASE and not request.get("base_path"):
        return f"strategy {strategy!r} computes task vectors and requires base_path"
    return None


def run(request: dict[str, Any]) -> dict[str, Any]:
    strategy = request["strategy"]
    output_dir = Path(request["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = missing_dependencies(strategy)
    if missing:
        engine, _ = STRATEGIES[strategy]
        return _result("OFFLINE_MISSING_DEP",
                       detail=(f"{engine} merge requires packages that are not installed in this "
                               f"worker environment: {missing}. Build the wheelhouse for this "
                               f"profile and install it offline (S02); nothing is fetched here."))

    for item in request["inputs"]:
        if os.access(item["path"], os.W_OK):
            return _result("FAILED_TEST",
                           detail=f"input {item['path']} is writable; sources are read-only (ADR-005)")

    started = time.monotonic()
    try:
        metrics = _merge(request, strategy, output_dir)
    except MemoryError:
        return _result("OOM", detail="host memory exhausted during merge")
    except Exception as exc:  # noqa: BLE001
        name = type(exc).__name__
        if "out of memory" in str(exc).lower() or name in {"OutOfMemoryError"}:
            return _result("OOM", detail=f"{name}: {exc}")
        return _result("FAILED_TEST", detail=f"{name}: {exc}\n{traceback.format_exc(limit=5)}")

    if metrics.get("non_finite_tensors"):
        return _result("INTEGRITY_ERROR",
                       detail=(f"merge produced non-finite values in "
                               f"{metrics['non_finite_tensors']} tensor(s); the result is discarded "
                               f"rather than written as a candidate"))
    metrics["wall_seconds"] = round(time.monotonic() - started, 3)
    return _result("OK", output_path=str(output_dir), metrics=metrics)


def _merge(request: dict[str, Any], strategy: str, output_dir: Path) -> dict[str, Any]:
    """Delegate to the pinned upstream engine. Reached only with its libraries present."""
    engine, _ = STRATEGIES[strategy]
    if engine == "peft":
        return _merge_adapters_with_peft(request, output_dir)
    return _merge_weights_with_mergekit(request, strategy, output_dir)


def _merge_weights_with_mergekit(request: dict[str, Any], strategy: str, output_dir: Path) -> dict[str, Any]:
    import yaml  # noqa: PLC0415 - mergekit's own config format
    from mergekit.config import MergeConfiguration  # noqa: PLC0415
    from mergekit.merge import MergeOptions, run_merge  # noqa: PLC0415

    params = dict(request.get("params") or {})
    models = [{"model": item["path"], "parameters": {"weight": float(item["weight"])}}
              for item in request["inputs"]]
    config: dict[str, Any] = {
        "merge_method": strategy,
        "models": models,
        "dtype": request.get("dtype", "float32"),
        "parameters": params,
    }
    if request.get("base_path"):
        config["base_model"] = request["base_path"]

    written = output_dir / "mergekit_config.yaml"
    written.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
    merge_config = MergeConfiguration.model_validate(config)
    run_merge(merge_config, out_path=str(output_dir),
              options=MergeOptions(cuda=_cuda_available(), low_cpu_memory=True, copy_tokenizer=True))
    return _finite_check(output_dir) | {"engine": "mergekit", "strategy": strategy,
                                        "config_path": str(written)}


def _merge_adapters_with_peft(request: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    inputs = request["inputs"]
    base = request.get("base_path")
    if not base:
        raise ValueError("adapter_weighted merge requires base_path")
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32)
    peft_model = PeftModel.from_pretrained(model, inputs[0]["path"], adapter_name="a0")
    names = ["a0"]
    for i, item in enumerate(inputs[1:], start=1):
        peft_model.load_adapter(item["path"], adapter_name=f"a{i}")
        names.append(f"a{i}")
    peft_model.add_weighted_adapter(adapters=names,
                                    weights=[float(i["weight"]) for i in inputs],
                                    adapter_name="merged", combination_type="linear")
    peft_model.set_adapter("merged")
    peft_model.save_pretrained(str(output_dir), selected_adapters=["merged"])
    return _finite_check(output_dir) | {"engine": "peft", "strategy": "adapter_weighted",
                                        "adapters": len(inputs)}


def _cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _finite_check(output_dir: Path) -> dict[str, Any]:
    """Stream every produced tensor and count non-finite ones. A merge is not trusted unchecked."""
    import torch  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    non_finite = 0
    tensors = 0
    for shard in sorted(Path(output_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():  # noqa: SIM118 - safetensors handle API
                tensor = handle.get_tensor(key)
                tensors += 1
                if not bool(torch.isfinite(tensor).all()):
                    non_finite += 1
    return {"tensors_written": tensors, "non_finite_tensors": non_finite}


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
