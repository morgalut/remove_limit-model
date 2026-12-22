"""Runtime profile, hashed lock and wheel-tag value objects (spec section 07).

Pure stdlib domain code: no filesystem or subprocess access here. A runtime profile is the
identity of one isolated worker environment; its digest changes whenever any field that can
change binary compatibility changes (OS, arch, Python ABI, libc, accelerator, driver, torch,
compiler, native libraries or lock hash).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .canonical import digest_of, is_digest
from .errors import InvariantViolation

WORKER_GROUPS: tuple[str, ...] = (
    "core", "merge", "train", "eval", "research", "teacher", "distributed", "inference",
)


class Accelerator(str, Enum):
    CPU = "cpu"
    CUDA = "cuda"
    ROCM = "rocm"
    METAL = "metal"


class ProfileStatus(str, Enum):
    """Validation status of a profile on the current host. There is deliberately no 'verified'
    value that can be set from configuration: verification is an evidence-backed gate outcome."""

    CANDIDATE = "candidate"
    UNSUPPORTED_ON_THIS_HOST = "unsupported_on_this_host"
    UNVALIDATED = "unvalidated"


_PROFILE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_ABI = re.compile(r"^cp3[0-9]{1,2}$")
_LIBC = re.compile(r"^(glibc_[0-9]+\.[0-9]+|musl_[0-9]+\.[0-9]+|none)$")


@dataclass(frozen=True)
class RuntimeProfile:
    profile_id: str
    os: str  # linux | macos | windows | wsl2
    arch: str  # x86_64 | aarch64 | arm64
    python_abi: str  # e.g. cp312
    python_version: str  # e.g. 3.12.3
    libc: str  # glibc_2.39 | musl_1.2 | none
    accelerator: Accelerator
    accelerator_version: str | None = None  # CUDA/ROCm toolkit version
    driver: str | None = None
    torch_version: str | None = None
    compiler: str | None = None
    native_libs: tuple[str, ...] = ()
    lock_hash: str | None = None  # sha256:<hex> digest of the hashed lock, None until locked

    def __post_init__(self) -> None:
        if not _PROFILE_ID.match(self.profile_id):
            raise InvariantViolation(f"invalid profile_id {self.profile_id!r}")
        if self.os not in {"linux", "macos", "windows", "wsl2"}:
            raise InvariantViolation(f"unknown os {self.os!r}")
        if self.arch not in {"x86_64", "aarch64", "arm64"}:
            raise InvariantViolation(f"unknown arch {self.arch!r}")
        if not _ABI.match(self.python_abi):
            raise InvariantViolation(f"python_abi must look like cp312, got {self.python_abi!r}")
        if not _LIBC.match(self.libc):
            raise InvariantViolation(f"invalid libc {self.libc!r}")
        if not isinstance(self.accelerator, Accelerator):
            raise InvariantViolation("accelerator must be an Accelerator")
        if self.accelerator is Accelerator.CPU and self.accelerator_version is not None:
            raise InvariantViolation("CPU profiles have no accelerator_version")
        if self.lock_hash is not None and not is_digest(self.lock_hash):
            raise InvariantViolation("lock_hash must be sha256:<64 hex> or None")
        if list(self.native_libs) != sorted(set(self.native_libs)):
            raise InvariantViolation("native_libs must be sorted and unique (deterministic identity)")

    @property
    def python_minor(self) -> int:
        return int(self.python_abi[3:])

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "os": self.os,
            "arch": self.arch,
            "python_abi": self.python_abi,
            "python_version": self.python_version,
            "libc": self.libc,
            "accelerator": self.accelerator.value,
            "accelerator_version": self.accelerator_version,
            "driver": self.driver,
            "torch_version": self.torch_version,
            "compiler": self.compiler,
            "native_libs": list(self.native_libs),
            "lock_hash": self.lock_hash,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RuntimeProfile":
        return cls(
            profile_id=d["profile_id"], os=d["os"], arch=d["arch"], python_abi=d["python_abi"],
            python_version=d["python_version"], libc=d["libc"],
            accelerator=Accelerator(d["accelerator"]),
            accelerator_version=d.get("accelerator_version"), driver=d.get("driver"),
            torch_version=d.get("torch_version"), compiler=d.get("compiler"),
            native_libs=tuple(d.get("native_libs", ())), lock_hash=d.get("lock_hash"),
        )

    def digest(self) -> str:
        """Deterministic identity: canonical JSON + SHA-256 of every compatibility field."""
        return digest_of({"kind": "runtime_profile", "v": 1, **self.to_dict()})


# --------------------------------------------------------------------------- hashed lock

_NAME_NORMALIZE = re.compile(r"[-_.]+")


def normalize_name(name: str) -> str:
    """PEP 503 normalized project name."""
    return _NAME_NORMALIZE.sub("-", name).lower()


_HEX64 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class LockEntry:
    name: str  # normalized
    version: str
    sha256: tuple[str, ...]  # sorted, unique lowercase hex digests
    extras: tuple[str, ...] = ()
    marker: str | None = None

    def __post_init__(self) -> None:
        if not self.name or normalize_name(self.name) != self.name:
            raise InvariantViolation(f"lock entry name must be PEP 503 normalized: {self.name!r}")
        if not self.version:
            raise InvariantViolation(f"{self.name}: version must be pinned")
        if not self.sha256:
            raise InvariantViolation(f"{self.name}: at least one sha256 hash is required")
        if any(not _HEX64.match(h) for h in self.sha256):
            raise InvariantViolation(f"{self.name}: hashes must be 64 lowercase hex chars")
        if list(self.sha256) != sorted(set(self.sha256)):
            raise InvariantViolation(f"{self.name}: hashes must be sorted and unique")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "sha256": list(self.sha256),
                "extras": list(self.extras), "marker": self.marker}


@dataclass(frozen=True)
class HashedLock:
    entries: tuple[LockEntry, ...]
    source_sha256: str | None = None  # sha256 of the lock file bytes, if parsed from a file

    def __post_init__(self) -> None:
        names = [e.name for e in self.entries]
        if len(set(names)) != len(names):
            raise InvariantViolation("duplicate project in lock")

    def by_name(self) -> dict[str, LockEntry]:
        return {e.name: e for e in self.entries}

    def digest(self) -> str:
        """Order-independent, formatting-independent identity of the locked set."""
        return digest_of({"kind": "hashed_lock", "v": 1,
                          "entries": [e.to_dict() for e in sorted(self.entries, key=lambda e: e.name)]})


# --------------------------------------------------------------------------- wheel tags


@dataclass(frozen=True)
class WheelFilename:
    """Parsed wheel filename (PEP 427 + PEP 425 compressed tag sets)."""

    filename: str
    name: str  # normalized
    version: str
    build: str | None
    python_tags: tuple[str, ...]
    abi_tags: tuple[str, ...]
    platform_tags: tuple[str, ...]

    def tags(self) -> list[tuple[str, str, str]]:
        return [(p, a, pl) for p in self.python_tags for a in self.abi_tags for pl in self.platform_tags]

    def to_dict(self) -> dict[str, Any]:
        return {"python": list(self.python_tags), "abi": list(self.abi_tags), "platform": list(self.platform_tags)}


def parse_wheel_filename(filename: str) -> WheelFilename:
    if not filename.endswith(".whl") or "/" in filename or "\\" in filename:
        raise InvariantViolation(f"not a wheel filename: {filename!r}")
    parts = filename[:-4].split("-")
    if len(parts) == 5:
        name, version, py, abi, plat = parts
        build = None
    elif len(parts) == 6:
        name, version, build, py, abi, plat = parts
        if not build[:1].isdigit():
            raise InvariantViolation(f"wheel build tag must start with a digit: {filename!r}")
    else:
        raise InvariantViolation(f"wheel filename must have 5 or 6 dash-separated parts: {filename!r}")
    if not all((name, version, py, abi, plat)):
        raise InvariantViolation(f"empty component in wheel filename {filename!r}")
    return WheelFilename(
        filename=filename, name=normalize_name(name), version=version, build=build,
        python_tags=tuple(py.split(".")), abi_tags=tuple(abi.split(".")), platform_tags=tuple(plat.split(".")),
    )


_MANYLINUX_LEGACY = {"manylinux1": (2, 5), "manylinux2010": (2, 12), "manylinux2014": (2, 17)}
_MANYLINUX = re.compile(r"^manylinux_(\d+)_(\d+)_(.+)$")
_MUSLLINUX = re.compile(r"^musllinux_(\d+)_(\d+)_(.+)$")
_MACOS = re.compile(r"^macosx_(\d+)_(\d+)_(.+)$")


def _platform_ok(tag: str, profile: RuntimeProfile) -> bool:
    if tag == "any":
        return True
    arch = profile.arch
    if profile.os in {"linux", "wsl2"}:
        if tag == f"linux_{arch}":
            return True
        for legacy, ver in _MANYLINUX_LEGACY.items():
            if tag == f"{legacy}_{arch}":
                return profile.libc.startswith("glibc_") and _libc_version(profile) >= ver
        m = _MANYLINUX.match(tag)
        if m:
            return (m.group(3) == arch and profile.libc.startswith("glibc_")
                    and _libc_version(profile) >= (int(m.group(1)), int(m.group(2))))
        m = _MUSLLINUX.match(tag)
        if m:
            return (m.group(3) == arch and profile.libc.startswith("musl_")
                    and _libc_version(profile) >= (int(m.group(1)), int(m.group(2))))
        return False
    if profile.os == "macos":
        m = _MACOS.match(tag)
        return bool(m) and m.group(3) in {arch, "universal2"}
    if profile.os == "windows":
        return tag == {"x86_64": "win_amd64", "arm64": "win_arm64"}.get(arch)
    return False


def _libc_version(profile: RuntimeProfile) -> tuple[int, int]:
    major, minor = profile.libc.split("_", 1)[1].split(".")
    return int(major), int(minor)


def _interp_abi_ok(py: str, abi: str, profile: RuntimeProfile) -> bool:
    minor = profile.python_minor
    cp = profile.python_abi
    if abi == cp:  # exact CPython ABI
        return py == cp
    if abi == "abi3":  # stable ABI: built for cp3X with X <= profile minor
        m = re.match(r"^cp3(\d+)$", py)
        return bool(m) and int(m.group(1)) <= minor
    if abi == "none":
        if py in {cp, "py3", f"py3{minor}"}:
            return True
        m = re.match(r"^py3(\d+)$", py)
        return bool(m) and int(m.group(1)) <= minor
    return False


def wheel_compatible(wheel: WheelFilename, profile: RuntimeProfile) -> bool:
    """True if any (python, abi, platform) tag triple of the wheel is installable on the profile."""
    return any(_interp_abi_ok(p, a, profile) and _platform_ok(pl, profile) for p, a, pl in wheel.tags())


@dataclass(frozen=True)
class ProfileEntry:
    """One row of the profile matrix (configs/profiles/profiles.json)."""

    profile: RuntimeProfile
    status: ProfileStatus
    status_reason: str
    worker_groups: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        unknown = set(self.worker_groups) - set(WORKER_GROUPS)
        if unknown:
            raise InvariantViolation(f"unknown worker groups {sorted(unknown)}")
        if not self.status_reason:
            raise InvariantViolation("status_reason is required")
