"""Which interpreter may execute which capability (vendor integration, stage S15).

The gap this closes: a capability contract names ``provider_repo_ids`` (which vendor code it
drives) and a *logical* ``runtime_profile_id`` (``train-gpu-profile``), while the subprocess
adapters in ``infrastructure/adapters/`` take a bare ``python=`` argument and default it to
``sys.executable`` — the core interpreter, which by rule 1 can never hold torch. Nothing joined the
two, so no capability could reach the vendor code preserved for it. This module is that join.

Three properties, each enforced by code rather than convention:

1. **Deny by default.** An interpreter is eligible only because a reviewed manifest entry names it.
   There is no discovery pass over ``environments/``, no "find an interpreter that happens to
   import torch", and no fallback to ``sys.executable``. An unresolved capability gets a reason,
   never a guess.

2. **Archive-only interpreters are refused outright.** Nine catalogued repositories are
   ``archive_only`` (refusal-direction / abliteration research) and several of their environments
   on this host do contain a complete torch + transformers stack, so a discovery-based resolver
   would cheerfully satisfy a *legitimate* training capability inside, say,
   ``environments/p-e-w__heretic``. The capability registry refuses such a repository as a
   *provider*, but nothing else stopped it being used as a *host interpreter*. :func:`load_environments`
   raises :class:`ArchiveOnlyInterpreterRefused` if a manifest entry names an archive-only
   ``repo_id`` **or** if its interpreter path lies inside an archive-only repository's environment
   directory — identity and location are checked independently, because either alone can be wrong.

3. **No execution here.** This module reads JSON and compares strings. Probing an environment for
   the distributions it holds is a separate, explicitly-run script
   (``scripts/probe_environments.py``) that writes the manifest; resolution is a pure function of
   the manifest and the catalog, so it is deterministic, offline, and reviewable in a diff.

Resolution requires *all* of a capability's providers in one environment. That matters: the
per-repository virtual environments on this host satisfy single-provider capabilities only, and
``training.sft.trl_peft`` declares ``huggingface__trl`` **and** ``huggingface__peft``. The trl
environment has no peft and the peft environment has no trl, so that capability resolves to
nothing here and says so, rather than running half-configured in whichever one came first.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ...domain.artifacts import Track
from ...domain.canonical import digest_of
from ...domain.capability import Capability
from ...domain.catalog import CatalogEntry
from ...domain.errors import InvariantViolation, PolicyViolation

MANIFEST_RELPATH = Path("manifests/runtime/environments.json")
MANIFEST_SCHEMA_VERSION = 1

#: Directory that holds per-repository interpreters. Used only to detect an archive-only *location*;
#: this module never lists it.
ENVIRONMENTS_DIRNAME = "environments"


class ArchiveOnlyInterpreterRefused(PolicyViolation):
    """A manifest entry named, or lived inside, an archive-only repository (AGENTS.md rule 4)."""


class CoreInterpreterRefused(PolicyViolation):
    """A manifest entry names the environment that is running core (AGENTS.md rule 1).

    Keyed on ``sys.prefix``, not on the executable, because the executable cannot express this. A
    venv's ``bin/python`` is a symlink to the base interpreter, so on a typical host the core
    interpreter and every worker environment are the *same binary*: ``/usr/bin/python3``,
    ``environments/arcee-ai__mergekit/bin/python`` and ``environments/p-e-w__heretic/bin/python``
    all have realpath ``/usr/bin/python3.12``. No predicate over the interpreter path — resolved,
    unresolved or root-prefixed — can distinguish them.

    What differs is the *environment*: ``sys.prefix`` is the tree whose ``site-packages`` the
    process imports from. Rule 1 says heavy libraries run only in a subprocess with "their own
    interpreter", and what makes one its own is a distinct prefix, so that is what is checked.

    This is host-dependent by design: a manifest valid where core runs from one prefix is correctly
    refused where core runs from an environment the manifest declares.
    """


class ResolutionReason(str, Enum):
    """Why a capability did or did not get an interpreter. One value per outcome, no catch-all."""

    RESOLVED = "resolved"
    NO_ENVIRONMENT_FOR_PROVIDERS = "no_environment_for_providers"
    PROFILE_NOT_SERVED = "profile_not_served"
    INTERPRETER_MISSING = "interpreter_missing"


@dataclass(frozen=True)
class EnvironmentRecord:
    """One reviewed interpreter and the vendor repositories it is declared to satisfy.

    ``distributions`` is evidence, not a gate: the authoritative dependency check is each worker's
    own ``missing_dependencies`` preflight, which runs inside the interpreter and uses
    ``importlib.util.find_spec``. Recording versions here lets a reviewer see what was probed and
    when without trusting this process to have probed it.
    """

    environment_id: str
    interpreter: str
    python_version: str
    repo_ids: tuple[str, ...]
    logical_profiles: tuple[str, ...]
    distributions: Mapping[str, str]
    provenance: Mapping[str, Any]
    #: ``sys.prefix`` and ``sys.base_prefix`` as the interpreter itself reported them at probe
    #: time. ``prefix`` is the isolation boundary rule 1 is actually about; see
    #: :class:`CoreInterpreterRefused`.
    prefix: str = ""
    base_prefix: str = ""

    def __post_init__(self) -> None:
        if not self.environment_id.strip():
            raise InvariantViolation("environment_id must not be empty")
        if not self.interpreter.strip():
            raise InvariantViolation(f"{self.environment_id}: interpreter must not be empty")
        if Path(self.interpreter).is_absolute():
            raise InvariantViolation(
                f"{self.environment_id}: interpreter must be a repository-relative path, got "
                f"{self.interpreter!r}; an absolute path is not portable between hosts, and it is "
                f"how the core interpreter would have to be named — so refusing it is also what "
                f"keeps a worker off the interpreter that runs core (AGENTS.md rule 1)")
        if ".." in Path(self.interpreter).parts:
            raise InvariantViolation(
                f"{self.environment_id}: interpreter {self.interpreter!r} escapes the repository "
                f"with '..'; a relative path that climbs out is an absolute path in disguise and "
                f"would defeat both the portability and the archive-only location checks")
        if not self.repo_ids:
            raise InvariantViolation(f"{self.environment_id}: at least one repo_id is required")
        if len(set(self.repo_ids)) != len(self.repo_ids):
            raise InvariantViolation(f"{self.environment_id}: duplicate repo_id")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EnvironmentRecord":
        return cls(
            environment_id=str(d["environment_id"]),
            interpreter=str(d["interpreter"]),
            python_version=str(d.get("python_version", "")),
            repo_ids=tuple(d["repo_ids"]),
            logical_profiles=tuple(d.get("logical_profiles", ())),
            distributions=dict(d.get("distributions") or {}),
            provenance=dict(d.get("provenance") or {}),
            prefix=str(d.get("prefix", "")),
            base_prefix=str(d.get("base_prefix", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"environment_id": self.environment_id, "interpreter": self.interpreter,
                "python_version": self.python_version, "repo_ids": list(self.repo_ids),
                "logical_profiles": list(self.logical_profiles),
                "distributions": dict(self.distributions), "provenance": dict(self.provenance),
                "prefix": self.prefix, "base_prefix": self.base_prefix}

    def interpreter_path(self, root: Path) -> Path:
        return Path(root) / self.interpreter

    def serves(self, repo_ids: Iterable[str]) -> bool:
        return set(repo_ids) <= set(self.repo_ids)

    @property
    def is_virtualenv(self) -> bool:
        """True when the interpreter reported a prefix distinct from its base prefix.

        Recorded and asserted for the current manifest, but **not** required on load: a standalone
        interpreter with its own prefix (a separate CPython install, a conda environment) satisfies
        rule 1 just as well, and requiring venv-ness would pre-constrain how the compatibility-group
        environments of finding F-2 may be built. The load-time rule is the weaker, truer one — the
        prefix must differ from core's.
        """
        return bool(self.prefix) and bool(self.base_prefix) and self.prefix != self.base_prefix


@dataclass(frozen=True)
class EnvironmentResolution:
    """The answer for one capability: an interpreter, or a reason there is none."""

    capability_id: str
    reason: ResolutionReason
    environment_id: str | None = None
    interpreter: Path | None = None
    detail: str = ""
    considered: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return self.reason is ResolutionReason.RESOLVED

    def to_dict(self) -> dict[str, Any]:
        return {"capability_id": self.capability_id, "reason": self.reason.value,
                "environment_id": self.environment_id,
                "interpreter": str(self.interpreter) if self.interpreter else None,
                "detail": self.detail, "considered": list(self.considered)}


def _archive_only_ids(catalog: Iterable[CatalogEntry]) -> frozenset[str]:
    return frozenset(e.repo_id for e in catalog if e.track is Track.ARCHIVE_ONLY)


def _path_owner(interpreter: str) -> str | None:
    """The repository whose environment directory holds ``interpreter``, if any.

    ``environments/<repo_id>/bin/python`` -> ``<repo_id>``. Checked independently of the entry's
    declared ``repo_ids`` so that a mislabelled entry cannot smuggle an archive-only interpreter
    through by simply not mentioning the repository it belongs to.
    """
    parts = Path(interpreter).parts
    if len(parts) >= 2 and parts[0] == ENVIRONMENTS_DIRNAME:
        return parts[1]
    return None


def core_prefix() -> str:
    """The prefix of the interpreter running core. Isolated so a test can state it explicitly."""
    return sys.prefix


def _refuse_core_environment(record: EnvironmentRecord, prefix: str) -> None:
    if record.prefix and prefix and Path(record.prefix) == Path(prefix):
        raise CoreInterpreterRefused(
            f"{record.environment_id}: declares prefix {record.prefix!r}, which is the environment "
            f"running core. Heavy libraries run only in a subprocess with their own interpreter "
            f"(AGENTS.md rule 1), and 'its own' means a distinct sys.prefix — the executable cannot "
            f"distinguish them, because a venv's bin/python is a symlink to the base interpreter.")


def load_environments(
    root: Path,
    catalog: Sequence[CatalogEntry],
    *,
    path: Path | None = None,
) -> tuple[EnvironmentRecord, ...]:
    """Read and police the runtime environment manifest.

    Raises :class:`ArchiveOnlyInterpreterRefused` for an archive-only identity or location, and
    :class:`InvariantViolation` for an unknown repository, a duplicate id or a bad schema version.
    A missing manifest is not an error: it means no interpreter has been reviewed, which resolves
    every capability to ``no_environment_for_providers`` with an honest detail.
    """
    manifest_path = Path(path) if path is not None else Path(root) / MANIFEST_RELPATH
    if not manifest_path.is_file():
        return ()
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    if doc.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise InvariantViolation(
            f"{manifest_path}: unsupported schema_version {doc.get('schema_version')!r}")

    known = {e.repo_id for e in catalog}
    archived = _archive_only_ids(catalog)
    records: list[EnvironmentRecord] = []
    seen: set[str] = set()
    for raw in doc.get("environments", []):
        record = EnvironmentRecord.from_dict(raw)
        if record.environment_id in seen:
            raise InvariantViolation(f"duplicate environment_id {record.environment_id!r}")
        seen.add(record.environment_id)

        forbidden = sorted(set(record.repo_ids) & archived)
        if forbidden:
            raise ArchiveOnlyInterpreterRefused(
                f"{record.environment_id}: declares archive-only repositories {forbidden}; these are "
                f"preserved as source only and may never be imported, built, installed or run "
                f"(AGENTS.md rule 4)")
        owner = _path_owner(record.interpreter)
        if owner is not None and owner in archived:
            raise ArchiveOnlyInterpreterRefused(
                f"{record.environment_id}: interpreter {record.interpreter!r} lives in the environment "
                f"of archive-only repository {owner!r}; a legitimate capability may not borrow an "
                f"interpreter built from archive-only source (AGENTS.md rule 4)")
        unknown = sorted(set(record.repo_ids) - known)
        if unknown:
            raise InvariantViolation(
                f"{record.environment_id}: repo_ids {unknown} are not in the catalog")
        _refuse_core_environment(record, core_prefix())
        records.append(record)
    return tuple(records)


class EnvironmentResolver:
    """Maps a capability to the one interpreter allowed to execute it.

    Construct with the *whole* catalog, not a filtered view: the archive-only refusals above are
    derived from it, so handing in a pre-filtered list would quietly disable them.
    """

    def __init__(self, root: Path | str, catalog: Sequence[CatalogEntry],
                 records: Iterable[EnvironmentRecord] | None = None) -> None:
        self.root = Path(root)
        self._catalog = tuple(catalog)
        self._archived = _archive_only_ids(self._catalog)
        self._records = (tuple(records) if records is not None
                         else load_environments(self.root, self._catalog))
        # Re-apply the identity refusal even when records are injected directly, so a caller that
        # builds records in code cannot bypass what load_environments enforces for the manifest.
        for record in self._records:
            forbidden = sorted(set(record.repo_ids) & self._archived)
            if forbidden:
                raise ArchiveOnlyInterpreterRefused(
                    f"{record.environment_id}: declares archive-only repositories {forbidden}")
            owner = _path_owner(record.interpreter)
            if owner is not None and owner in self._archived:
                raise ArchiveOnlyInterpreterRefused(
                    f"{record.environment_id}: interpreter lives in archive-only {owner!r}")
            _refuse_core_environment(record, core_prefix())

    @property
    def records(self) -> tuple[EnvironmentRecord, ...]:
        return self._records

    def digest(self) -> str:
        """Content identity of the resolver's inputs, for a run's evidence."""
        return digest_of({"schema_version": MANIFEST_SCHEMA_VERSION,
                          "environments": [r.to_dict() for r in self._records]})

    def resolve(self, capability: Capability) -> EnvironmentResolution:
        """The interpreter for ``capability``, or the reason there is none.

        Selection is deterministic: among environments that serve every provider and the
        capability's logical profile, the most specific one wins (fewest repositories it also
        serves), then the lowest ``environment_id``.
        """
        providers = tuple(capability.provider_repo_ids)
        forbidden = sorted(set(providers) & self._archived)
        if forbidden:
            # Defence in depth. CapabilityRegistry refuses to register such a capability as
            # executable at all, so reaching this line means the registry was bypassed.
            raise ArchiveOnlyInterpreterRefused(
                f"{capability.capability_id}: archive-only providers {forbidden} can never be executed")

        serving = [r for r in self._records if r.serves(providers)]
        if not serving:
            return EnvironmentResolution(
                capability.capability_id, ResolutionReason.NO_ENVIRONMENT_FOR_PROVIDERS,
                detail=(f"no reviewed environment provides all of {sorted(providers)} together; "
                        f"{len(self._records)} environment(s) are declared. A capability with "
                        f"several providers needs them in one interpreter."),
                considered=tuple(r.environment_id for r in self._records))

        profiled = [r for r in serving if capability.runtime_profile_id in r.logical_profiles]
        if not profiled:
            return EnvironmentResolution(
                capability.capability_id, ResolutionReason.PROFILE_NOT_SERVED,
                detail=(f"environment(s) {[r.environment_id for r in serving]} provide "
                        f"{sorted(providers)} but none declares logical profile "
                        f"{capability.runtime_profile_id!r}"),
                considered=tuple(r.environment_id for r in serving))

        chosen = sorted(profiled, key=lambda r: (len(r.repo_ids), r.environment_id))[0]
        interpreter = chosen.interpreter_path(self.root)
        if not interpreter.is_file():
            return EnvironmentResolution(
                capability.capability_id, ResolutionReason.INTERPRETER_MISSING,
                environment_id=chosen.environment_id, interpreter=interpreter,
                detail=(f"environment {chosen.environment_id} is declared but its interpreter "
                        f"{chosen.interpreter} is not present on this host"),
                considered=tuple(r.environment_id for r in profiled))

        return EnvironmentResolution(
            capability.capability_id, ResolutionReason.RESOLVED,
            environment_id=chosen.environment_id, interpreter=interpreter,
            detail=(f"{chosen.environment_id} serves {sorted(providers)} on Python "
                    f"{chosen.python_version or 'unrecorded'}"),
            considered=tuple(r.environment_id for r in profiled))

    def resolve_all(self, capabilities: Iterable[Capability]) -> dict[str, EnvironmentResolution]:
        return {c.capability_id: self.resolve(c)
                for c in sorted(capabilities, key=lambda c: c.capability_id)}


__all__ = ["ArchiveOnlyInterpreterRefused", "CoreInterpreterRefused", "EnvironmentRecord",
           "EnvironmentResolution", "EnvironmentResolver", "MANIFEST_RELPATH",
           "MANIFEST_SCHEMA_VERSION", "ResolutionReason", "core_prefix", "load_environments"]
