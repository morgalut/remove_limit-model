"""Sandboxed execution of untrusted Python solutions (spec sections 07, 12).

Layers applied to every run:
* ``python3 -I`` (isolated mode: no user site, PYTHON* env ignored, script dir not on sys.path);
* fresh empty temporary working directory, program file kept in a separate temp directory;
* environment fully cleared (``env={}``);
* ``resource.setrlimit``: CPU seconds, address space, max file size, NPROC (blocks fork), no core
  dumps, small open-file limit; new session so the whole process group is killed on timeout;
* wall-clock timeout;
* network: if ``unshare -rn`` works on this host, the child runs in a new user+network namespace
  with no interfaces except a down loopback (real kernel-level isolation). Otherwise an in-process
  socket guard is prepended; that is a tripwire, NOT isolation, and the result records
  ``network_isolation = "inprocess_guard_only"`` so callers can refuse it for release evidence.

Limitations (documented, not solved here): the child can still *read* files readable by the
current user (no mount namespace / chroot). Release-grade isolation requires a container or
bubblewrap-style mount + network namespace with a read-only root (spec section 12).
"""

from __future__ import annotations

import functools
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass

_MAX_CAPTURE = 64 * 1024

_GUARD_PRELUDE = '''\
import socket as _s
def _blocked(*a, **k):
    raise OSError("network disabled by sandbox guard")
_s.socket.connect = _blocked
_s.socket.connect_ex = _blocked
_s.create_connection = _blocked
_s.getaddrinfo = _blocked
del _s, _blocked
'''


@dataclass(frozen=True)
class SandboxLimits:
    wall_timeout_s: float = 10.0
    cpu_seconds: int = 5
    address_space_bytes: int = 512 * 1024 * 1024
    file_size_bytes: int = 1024 * 1024
    nproc: int = 1
    open_files: int = 64


@dataclass(frozen=True)
class SandboxResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    network_isolation: str  # "netns" | "inprocess_guard_only"
    interpreter: str

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["duration_s"] = round(self.duration_s, 3)
        return d


@functools.lru_cache(maxsize=1)
def netns_available() -> bool:
    """True if an unprivileged user+network namespace can be created on this host."""
    exe = shutil.which("unshare")
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "-rn", "true"], capture_output=True, timeout=5, env={})
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def _limits_preexec(limits: SandboxLimits):
    def apply() -> None:  # runs in the child between fork and exec
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (limits.address_space_bytes, limits.address_space_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.file_size_bytes, limits.file_size_bytes))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (limits.open_files, limits.open_files))
        # Applied last: NPROC is per-user, so it also blocks the sandboxed program from forking.
        resource.setrlimit(resource.RLIMIT_NPROC, (limits.nproc, limits.nproc))

    return apply


def _decode(b: bytes | None) -> str:
    return (b or b"")[:_MAX_CAPTURE].decode("utf-8", errors="replace")


def run_python_sandboxed(source: str, *, limits: SandboxLimits | None = None,
                         require_netns: bool = False) -> SandboxResult:
    limits = limits or SandboxLimits()
    use_netns = netns_available()
    if require_netns and not use_netns:
        raise RuntimeError("network namespace isolation required but unavailable on this host")
    program = source if use_netns else _GUARD_PRELUDE + source
    with tempfile.TemporaryDirectory(prefix="s07-prog-") as prog_dir, \
            tempfile.TemporaryDirectory(prefix="s07-cwd-") as cwd:
        prog = os.path.join(prog_dir, "solution.py")
        with open(prog, "x", encoding="utf-8") as fh:
            fh.write(program)
        os.chmod(prog, 0o400)
        argv = [sys.executable, "-I", prog]
        if use_netns:
            argv = [shutil.which("unshare") or "unshare", "-rn", *argv]
        start = time.monotonic()
        proc = subprocess.Popen(argv, cwd=cwd, env={}, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                preexec_fn=_limits_preexec(limits), start_new_session=True,
                                close_fds=True)
        timed_out = False
        try:
            out, err = proc.communicate(timeout=limits.wall_timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, err = proc.communicate()
        duration = time.monotonic() - start
    return SandboxResult(
        returncode=proc.returncode, stdout=_decode(out), stderr=_decode(err), timed_out=timed_out,
        duration_s=duration, network_isolation="netns" if use_netns else "inprocess_guard_only",
        interpreter=f"{sys.executable} -I",
    )
