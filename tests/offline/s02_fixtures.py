"""Fixture builders for S02: a real, valid wheel and a matching hashed lock, built offline.

The wheel is assembled with stdlib ``zipfile`` per PEP 427 (including a correct RECORD), so the
offline-install test exercises real pip rather than a stub. Nothing here touches the network.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import zipfile
from pathlib import Path

DIST_NAME = "s02-demo-pkg"
IMPORT_NAME = "s02_demo_pkg"
VERSION = "1.0.0"


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={digest}"


def build_wheel(dest_dir: Path, *, version: str = VERSION, tag: str = "py3-none-any") -> Path:
    """Write a minimal valid wheel into ``dest_dir`` and return its path."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dist_info = f"{IMPORT_NAME}-{version}.dist-info"
    files: dict[str, bytes] = {
        f"{IMPORT_NAME}/__init__.py": b'"""S02 offline-install fixture."""\n\nVALUE = 42\n',
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {DIST_NAME}\nVersion: {version}\n"
            "Summary: S02 offline install fixture\nLicense: MIT\n"
        ).encode("utf-8"),
        f"{dist_info}/WHEEL": (
            f"Wheel-Version: 1.0\nGenerator: s02-fixture\nRoot-Is-Purelib: true\nTag: {tag}\n"
        ).encode("utf-8"),
        f"{dist_info}/top_level.txt": f"{IMPORT_NAME}\n".encode("utf-8"),
    }
    record = io.StringIO()
    writer = csv.writer(record, lineterminator="\n")
    for name, data in files.items():
        writer.writerow([name, _record_hash(data), len(data)])
    writer.writerow([f"{dist_info}/RECORD", "", ""])
    files[f"{dist_info}/RECORD"] = record.getvalue().encode("utf-8")

    wheel_path = dest_dir / f"{IMPORT_NAME}-{version}-{tag}.whl"
    with zipfile.ZipFile(wheel_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return wheel_path


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_lock(path: Path, wheel: Path, *, name: str = DIST_NAME, version: str = VERSION) -> Path:
    """Write a hashed, fully pinned requirements lock for ``wheel``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{name}=={version} \\\n    --hash=sha256:{sha256_of(wheel)}\n", encoding="utf-8")
    return path
