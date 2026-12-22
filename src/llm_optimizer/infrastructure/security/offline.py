"""Process-level network guard for offline mode.

This is a defence-in-depth tripwire for tests and dry runs, NOT a security sandbox
(spec section 07: environment variables and in-process guards are not a sandbox;
real offline verification uses an OS network namespace with no egress).
"""

from __future__ import annotations

import contextlib
import os
import socket
from collections.abc import Iterator

from ...domain.errors import NetworkDisabledError

OFFLINE_ENV = {
    "PIP_NO_INDEX": "1",
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def _blocked(*_args: object, **_kwargs: object) -> None:
    raise NetworkDisabledError("network access attempted while offline mode is enforced")


@contextlib.contextmanager
def network_disabled() -> Iterator[None]:
    """Block socket creation and DNS resolution inside the current process."""
    saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
    socket.socket.connect = _blocked  # type: ignore[method-assign,assignment]
    socket.socket.connect_ex = _blocked  # type: ignore[method-assign,assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]
    socket.getaddrinfo = _blocked  # type: ignore[assignment]
    old_env = {k: os.environ.get(k) for k in OFFLINE_ENV}
    os.environ.update(OFFLINE_ENV)
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo = saved  # type: ignore[method-assign,assignment]
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
