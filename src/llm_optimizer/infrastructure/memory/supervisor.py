"""Worker process supervision and teardown (spec section 09, stage S06).

A worker runs in its own process group. On timeout, crash or normal exit the whole group is torn
down (SIGTERM, then SIGKILL after a grace period), so an orphaned child cannot keep holding device
memory after its lease is gone. The caller's resource leases are released in a ``finally`` block,
which is what makes "child exited" and "child was killed" indistinguishable from the scheduler's
point of view: in both cases the memory is accounted as free.

Nothing here imports torch; the worker is any argv, and tests use ``python3 -c``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

GRACE_SECONDS = 3.0


@dataclass(frozen=True)
class SupervisedResult:
    argv: tuple[str, ...]
    exit_code: int | None       # None when the process had to be killed and reported no status
    timed_out: bool
    killed: bool
    seconds: float
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and not self.killed

    def to_dict(self) -> dict[str, Any]:
        return {"argv": list(self.argv), "exit_code": self.exit_code, "timed_out": self.timed_out,
                "killed": self.killed, "seconds": round(self.seconds, 3), "ok": self.ok}


def _terminate_group(proc: subprocess.Popen, grace: float = GRACE_SECONDS) -> bool:
    """SIGTERM the process group, then SIGKILL anything still alive. True if a kill was needed."""
    killed = False
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, OSError):
        return False
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, grace)):
        if proc.poll() is not None and sig is signal.SIGKILL:
            break
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, OSError):
            break
        if sig is signal.SIGKILL:
            killed = True
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.02)
        if proc.poll() is not None:
            break
    return killed


def supervise(argv: Sequence[str], *, timeout: float = 600.0, env: Mapping[str, str] | None = None,
              cwd: str | None = None, grace: float = GRACE_SECONDS) -> SupervisedResult:
    """Run ``argv`` in its own process group and guarantee the group is gone when this returns."""
    start = time.monotonic()
    proc = subprocess.Popen(list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            env=dict(env) if env is not None else None, cwd=cwd, start_new_session=True)
    timed_out = False
    killed = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        killed = _terminate_group(proc, grace)
        try:
            stdout, stderr = proc.communicate(timeout=grace)
        except subprocess.TimeoutExpired:  # pragma: no cover - the group refused to die
            stdout, stderr = "", ""
    finally:
        if proc.poll() is None:
            killed = _terminate_group(proc, grace) or killed
    return SupervisedResult(argv=tuple(argv), exit_code=proc.returncode, timed_out=timed_out, killed=killed,
                            seconds=time.monotonic() - start, stdout=stdout or "", stderr=stderr or "")


def group_is_gone(pgid: int) -> bool:
    """True if no process remains in ``pgid``."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # pragma: no cover - exists but not ours
        return False
    return False
