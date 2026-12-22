"""File hashing and manifest signing (spec sections 06/07).

SIGNING PLACEHOLDER: manifests are signed with HMAC-SHA256 using a local secret key file.
This is a *stdlib-only integrity placeholder*, not a publicly verifiable signature: anyone who
can verify can also forge, and the key must stay on the owner's machine. Real offline
asymmetric signing (e.g. Ed25519/minisign/GPG/sigstore-offline) needs a dependency or external
tool and is an open owner decision (S02 decision D-S02-01). Keys are never written into the
repository, CAS, logs or manifests; only a key fingerprint (``key_id``) is recorded.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import stat
from pathlib import Path
from typing import Any

from ...domain.canonical import canonical_json
from ...domain.errors import DomainError

SIGNATURE_ALGORITHM = "hmac-sha256"
SIGNING_NOTE = ("HMAC-SHA256 integrity placeholder with a local owner key; not an asymmetric signature. "
                "Asymmetric offline signing is a pending owner decision (D-S02-01).")
_CHUNK = 1024 * 1024


class IntegrityError(DomainError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_key_file(path: Path) -> Path:
    """Create a new 32-byte random key with mode 0600. Never overwrites an existing key."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(secrets.token_bytes(32))
    return path


def load_key(path: Path) -> bytes:
    path = Path(path)
    st = path.stat()
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise IntegrityError(f"signing key {path} must not be group/other accessible (chmod 600)")
    key = path.read_bytes()
    if len(key) < 32:
        raise IntegrityError("signing key must be at least 32 bytes")
    return key


def key_id(key: bytes) -> str:
    """Public fingerprint of the key (domain-separated hash), safe to record."""
    return "hmac-key:" + hashlib.sha256(b"llmopt-key-id-v1\x00" + key).hexdigest()[:32]


def _payload(document: dict[str, Any]) -> bytes:
    body = {k: v for k, v in document.items() if k != "signature"}
    return canonical_json(body).encode("utf-8")


def sign_document(document: dict[str, Any], key: bytes) -> dict[str, Any]:
    """Return a copy of ``document`` with a ``signature`` block over its canonical JSON."""
    mac = hmac.new(key, _payload(document), hashlib.sha256).hexdigest()
    signed = {k: v for k, v in document.items() if k != "signature"}
    signed["signature"] = {"algorithm": SIGNATURE_ALGORITHM, "key_id": key_id(key), "value": mac,
                           "note": SIGNING_NOTE}
    return signed


def verify_document(document: dict[str, Any], key: bytes) -> None:
    sig = document.get("signature")
    if not isinstance(sig, dict) or sig.get("algorithm") != SIGNATURE_ALGORITHM:
        raise IntegrityError("missing or unsupported signature")
    if sig.get("key_id") != key_id(key):
        raise IntegrityError("signature key_id does not match the supplied key")
    expected = hmac.new(key, _payload(document), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, str(sig.get("value", ""))):
        raise IntegrityError("signature mismatch: document was modified or signed with another key")
