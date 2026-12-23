"""Subprocess adapter for training workers (stage S08).

Implements ``application.generate_candidate.CandidateWorkerPort`` by running a worker script in its
own process group and exchanging JSON on stdin/stdout. The core never imports the worker, so torch
stays outside ``src/llm_optimizer`` (AGENTS.md rule 1), and a hung worker is torn down with its
children by the S06 supervisor rather than left holding device memory.

The adapter is deliberately strict about the contract: an unparseable or incomplete result is a
``FAILED_TEST``, not an optimistic success, and an output path outside the request's ``output_dir``
is refused — a worker may not write anywhere it likes.
"""

from __future__ import annotations

import json
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ...application.generate_candidate import CandidateJobRequest, CandidateJobResult
from ...domain.errors import ReasonCode
from ..memory.supervisor import supervise
from ..security.offline import OFFLINE_ENV

VALID_REASONS = {r.value for r in ReasonCode}


@dataclass(frozen=True)
class WorkerInvocation:
    """What was actually run, for the stage evidence."""

    argv: tuple[str, ...]
    exit_code: int | None
    timed_out: bool
    killed: bool
    seconds: float
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"argv": list(self.argv), "exit_code": self.exit_code, "timed_out": self.timed_out,
                "killed": self.killed, "seconds": round(self.seconds, 3),
                "reason_code": self.reason_code, "detail": self.detail[:2000]}


class SubprocessTrainingWorker:
    """Runs ``python3 <script>`` per candidate, feeding it the request as JSON on stdin."""

    def __init__(self, script: Path | str, *, python: str | None = None,
                 env: Mapping[str, str] | None = None, extra_args: Sequence[str] = (),
                 dataset_paths: Mapping[str, Path | str] | None = None) -> None:
        self.script = Path(script)
        self.python = python or sys.executable
        self.extra_args = tuple(extra_args)
        self._env = dict(env) if env is not None else None
        self.dataset_paths = {k: Path(v) for k, v in (dataset_paths or {}).items()}
        self.invocations: list[WorkerInvocation] = []

    # ------------------------------------------------------------------ env
    def environment(self) -> dict[str, str]:
        """Offline by default: the worker inherits no proxy or index settings."""
        if self._env is not None:
            return dict(self._env)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("PIP_", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"))}
        env.update(OFFLINE_ENV)
        env["PYTHONNOUSERSITE"] = "1"
        return env

    # ------------------------------------------------------------------ port
    def train(self, request: CandidateJobRequest) -> CandidateJobResult:
        if not self.script.is_file():
            return self._record(request, ("<missing>",), None, False, False, 0.0,
                                ReasonCode.OFFLINE_MISSING_DEP,
                                f"worker script {self.script} does not exist")
        argv = (self.python, "-I", str(self.script), *self.extra_args)
        spec = request.spec.to_dict()
        if self.dataset_paths:
            for binding in spec["datasets"]:
                path = self.dataset_paths.get(binding["dataset_id"])
                if path is None or not path.is_file() or path.is_symlink():
                    return self._record(request, argv, None, False, False, 0.0,
                                        ReasonCode.OFFLINE_MISSING_DEP,
                                        f"local train snapshot missing for {binding['dataset_id']!r}")
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                if "sha256:" + digest.hexdigest() != binding["content_hash"]:
                    return self._record(request, argv, None, False, False, 0.0,
                                        ReasonCode.INTEGRITY_ERROR,
                                        f"local train snapshot digest mismatch for {binding['dataset_id']!r}")
                binding["local_path"] = str(path.resolve())
        payload = json.dumps({**request.to_dict(), "spec": spec})

        proc = supervise_with_input(argv, payload, timeout=float(request.timeout_seconds),
                                    env=self.environment())
        if proc.timed_out:
            return self._record(request, argv, proc.exit_code, True, proc.killed, proc.seconds,
                                ReasonCode.TIMEOUT,
                                f"worker exceeded {request.timeout_seconds}s and was torn down")
        try:
            body = json.loads(proc.stdout or "")
        except json.JSONDecodeError:
            tail = (proc.stderr or proc.stdout or "").strip()[-800:]
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                ReasonCode.FAILED_TEST,
                                f"worker produced no parseable result (exit {proc.exit_code}): {tail}")

        raw_reason = str(body.get("reason_code", ""))
        if proc.exit_code != 0:
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                ReasonCode.FAILED_TEST,
                                f"worker exited {proc.exit_code} despite returning {raw_reason!r}")
        if raw_reason not in VALID_REASONS:
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                ReasonCode.FAILED_TEST,
                                f"worker returned unknown reason_code {raw_reason!r}")
        reason = ReasonCode(raw_reason)
        detail = str(body.get("detail", ""))

        if reason is not ReasonCode.OK:
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                reason, detail)

        output = body.get("output_path")
        if not output:
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                ReasonCode.FAILED_TEST, "worker reported OK without an output_path")
        output_path = Path(output).resolve()
        allowed = Path(request.output_dir).resolve()
        if output_path != allowed and allowed not in output_path.parents:
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                ReasonCode.FAILED_TEST,
                                f"worker wrote outside its output_dir: {output_path} not under {allowed}")
        if not output_path.exists():
            return self._record(request, argv, proc.exit_code, False, proc.killed, proc.seconds,
                                ReasonCode.FAILED_TEST, f"declared output {output_path} does not exist")

        self.invocations.append(WorkerInvocation(argv, proc.exit_code, False, proc.killed, proc.seconds,
                                                 reason.value, detail))
        return CandidateJobResult(reason_code=ReasonCode.OK, output_path=output_path,
                                  train_metrics=dict(body.get("train_metrics") or {}), detail=detail)

    def _record(self, request: CandidateJobRequest, argv: Sequence[str], exit_code: int | None,
                timed_out: bool, killed: bool, seconds: float, reason: ReasonCode,
                detail: str) -> CandidateJobResult:
        self.invocations.append(WorkerInvocation(tuple(argv), exit_code, timed_out, killed, seconds,
                                                 reason.value, detail))
        return CandidateJobResult(reason_code=reason, output_path=None, train_metrics={}, detail=detail)

    def report(self) -> dict[str, Any]:
        return {"script": str(self.script), "python": self.python,
                "invocations": [i.to_dict() for i in self.invocations]}


def supervise_with_input(argv: Sequence[str], payload: str, *, timeout: float,
                         env: Mapping[str, str] | None = None):
    """``supervise`` plus stdin. Writes the payload to a pipe, then supervises as usual."""
    import subprocess
    import tempfile
    import time

    from ..memory.supervisor import SupervisedResult, _terminate_group

    start = time.monotonic()
    with tempfile.TemporaryFile("w+") as stdin_file:
        stdin_file.write(payload)
        stdin_file.seek(0)
        proc = subprocess.Popen(list(argv), stdin=stdin_file, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True,
                                env=dict(env) if env is not None else None, start_new_session=True)
        timed_out = False
        killed = False
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            killed = _terminate_group(proc)
            try:
                stdout, stderr = proc.communicate(timeout=3.0)
            except subprocess.TimeoutExpired:  # pragma: no cover
                stdout, stderr = "", ""
        finally:
            if proc.poll() is None:
                killed = _terminate_group(proc) or killed
    return SupervisedResult(argv=tuple(argv), exit_code=proc.returncode, timed_out=timed_out,
                            killed=killed, seconds=time.monotonic() - start,
                            stdout=stdout or "", stderr=stderr or "")


__all__ = ["SubprocessTrainingWorker", "WorkerInvocation", "supervise_with_input"]
