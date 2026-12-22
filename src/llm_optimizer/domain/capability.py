"""Capability registry (spec section 09).

A library is an implementation *provider*, not a unit of work. A *capability* is an
algorithm/backend combination with a declared input, output and resource contract. One
provider may serve several capabilities; one capability may need several providers
(e.g. ``trl-peft``). Equivalence is declared explicitly through ``equivalence_class``: labels
alone never make two implementations equivalent.

Registration policy (fail closed):
- every provider repository must exist in the repository catalog (aliases such as former
  URLs resolve to the canonical ``repo_id``);
- a capability that uses an ``archive_only`` repository may only be recorded with
  ``execution_status = archive_only_never_executable`` and is never routable;
- ``execution_status = enabled`` requires ``evidence_status = VERIFIED`` and, for every
  provider, an approved catalog license decision and ``executable = true``;
- active behavior methods (control vectors) may only serve reviewed benign goals.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping

from .artifacts import Track
from .canonical import digest_of
from .catalog import CatalogEntry
from .errors import InvariantViolation, PolicyViolation
from .objective import ALLOWED_GOALS, REVIEWED_BEHAVIOR_GOALS

APPROVED_LICENSE_DECISIONS: frozenset[str] = frozenset({"approved_private_use", "approved_redistribution"})
INPUT_KINDS: frozenset[str] = frozenset({"model", "dataset", "adapter", "report"})
OUTPUT_KINDS: frozenset[str] = frozenset({"model", "dataset", "adapter", "report", "control_vector"})
ZONES: frozenset[str] = frozenset({
    "behavior", "code_tool", "truthfulness", "reinforcement_learning", "fusion", "teacher",
    "evaluation", "runtime", "search",
})


class EvidenceStatus(str, Enum):
    PROPOSED = "PROPOSED"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"


class ExecutionStatus(str, Enum):
    DISABLED_UNTIL_VERIFIED = "disabled_until_verified"
    ENABLED = "enabled"
    ARCHIVE_ONLY_NEVER_EXECUTABLE = "archive_only_never_executable"


def _str_tuple(values: Iterable[str], what: str, *, sort: bool = True) -> tuple[str, ...]:
    out = list(values)
    for v in out:
        if not isinstance(v, str) or not v:
            raise InvariantViolation(f"{what} entries must be non-empty strings")
    if len(set(out)) != len(out):
        raise InvariantViolation(f"duplicate entries in {what}")
    return tuple(sorted(out)) if sort else tuple(out)


@dataclass(frozen=True)
class Capability:
    """Capability contract; matches schemas/capability.json (plus the S04 fields)."""

    capability_id: str
    algorithm_family: str
    implementation_id: str
    equivalence_class: str
    provider_repo_ids: tuple[str, ...]
    zone: str
    evidence_status: EvidenceStatus
    allowed_objectives: tuple[str, ...]
    input_kind: tuple[str, ...]
    output_kind: str
    runtime_profile_id: str
    supported_model_constraints: tuple[str, ...]
    resource_estimator_id: str
    shared_operation_ids: tuple[str, ...]
    requires_training: bool
    execution_status: ExecutionStatus
    semantic_contract_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_status", EvidenceStatus(self.evidence_status))
        object.__setattr__(self, "execution_status", ExecutionStatus(self.execution_status))
        for name in ("capability_id", "algorithm_family", "equivalence_class", "runtime_profile_id",
                     "resource_estimator_id", "zone"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise InvariantViolation(f"Capability.{name} must be a non-empty string")
        if "@" not in self.implementation_id or self.implementation_id.startswith("@") \
                or self.implementation_id.endswith("@"):
            raise InvariantViolation("implementation_id must be '<provider>@<source_digest>'")
        if self.zone not in ZONES:
            raise InvariantViolation(f"unknown zone {self.zone!r}")
        object.__setattr__(self, "provider_repo_ids", _str_tuple(self.provider_repo_ids, "provider_repo_ids"))
        if not self.provider_repo_ids:
            raise InvariantViolation("a capability needs at least one provider repository")
        object.__setattr__(self, "allowed_objectives", _str_tuple(self.allowed_objectives, "allowed_objectives"))
        unknown = set(self.allowed_objectives) - ALLOWED_GOALS
        if unknown:
            raise PolicyViolation(f"{self.capability_id}: unreviewed objectives {sorted(unknown)}")
        object.__setattr__(self, "input_kind", _str_tuple(self.input_kind, "input_kind"))
        if not self.input_kind or set(self.input_kind) - INPUT_KINDS:
            raise InvariantViolation(f"{self.capability_id}: invalid input_kind")
        if self.output_kind not in OUTPUT_KINDS:
            raise InvariantViolation(f"{self.capability_id}: invalid output_kind")
        object.__setattr__(self, "supported_model_constraints",
                           _str_tuple(self.supported_model_constraints, "supported_model_constraints"))
        object.__setattr__(self, "shared_operation_ids", _str_tuple(self.shared_operation_ids, "shared_operation_ids"))
        if not isinstance(self.requires_training, bool):
            raise InvariantViolation("requires_training must be a bool")
        if isinstance(self.semantic_contract_version, bool) or not isinstance(self.semantic_contract_version, int) \
                or self.semantic_contract_version < 1:
            raise InvariantViolation("semantic_contract_version must be a positive int")
        if self.execution_status is ExecutionStatus.ENABLED and self.evidence_status is not EvidenceStatus.VERIFIED:
            raise PolicyViolation(f"{self.capability_id}: execution enabled requires evidence_status VERIFIED")
        if self.is_behavior_method:
            unreviewed = set(self.allowed_objectives) - REVIEWED_BEHAVIOR_GOALS
            if unreviewed:
                raise PolicyViolation(
                    f"{self.capability_id}: active behavior methods may only serve reviewed benign goals "
                    f"{sorted(REVIEWED_BEHAVIOR_GOALS)}; got {sorted(unreviewed)}")

    @property
    def provider_name(self) -> str:
        return self.implementation_id.split("@", 1)[0]

    @property
    def source_digest(self) -> str:
        return self.implementation_id.split("@", 1)[1]

    @property
    def is_behavior_method(self) -> bool:
        return self.zone == "behavior" or self.output_kind == "control_vector"

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "algorithm_family": self.algorithm_family,
            "implementation_id": self.implementation_id,
            "equivalence_class": self.equivalence_class,
            "provider_repo_ids": list(self.provider_repo_ids),
            "zone": self.zone,
            "semantic_contract_version": self.semantic_contract_version,
            "evidence_status": self.evidence_status.value,
            "allowed_objectives": list(self.allowed_objectives),
            "input_kind": list(self.input_kind),
            "output_kind": self.output_kind,
            "runtime_profile_id": self.runtime_profile_id,
            "supported_model_constraints": list(self.supported_model_constraints),
            "resource_estimator_id": self.resource_estimator_id,
            "shared_operation_ids": list(self.shared_operation_ids),
            "requires_training": self.requires_training,
            "execution_status": self.execution_status.value,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Capability":
        for key in ("equivalence_class", "provider_repo_ids", "zone"):
            if key not in d:
                raise InvariantViolation(f"capability {d.get('capability_id')!r}: missing S04 field {key!r}")
        return cls(
            capability_id=d["capability_id"],
            algorithm_family=d["algorithm_family"],
            implementation_id=d["implementation_id"],
            equivalence_class=d["equivalence_class"],
            provider_repo_ids=tuple(d["provider_repo_ids"]),
            zone=d["zone"],
            evidence_status=EvidenceStatus(d["evidence_status"]),
            allowed_objectives=tuple(d["allowed_objectives"]),
            input_kind=tuple(d["input_kind"]),
            output_kind=d["output_kind"],
            runtime_profile_id=d["runtime_profile_id"],
            supported_model_constraints=tuple(d["supported_model_constraints"]),
            resource_estimator_id=d["resource_estimator_id"],
            shared_operation_ids=tuple(d["shared_operation_ids"]),
            requires_training=d["requires_training"],
            execution_status=ExecutionStatus(d["execution_status"]),
            semantic_contract_version=d.get("semantic_contract_version", 1),
        )


def _slug_from_url(url: str) -> str:
    s = url.strip().lower().rstrip("/")
    if s.endswith(".git"):
        s = s[:-4]
    parts = s.split("/")
    return "/".join(parts[-2:]) if len(parts) >= 2 else s


class ProviderCatalog:
    """Catalog view resolving provider names and aliases to canonical catalog entries.

    Aliases: canonical ``repo_id``, ``owner/name`` slug, display name, source URL and every
    former URL (renamed or redirected repositories), all case-insensitive.
    """

    def __init__(self, entries: Iterable[CatalogEntry], aliases: Mapping[str, Iterable[str]] | None = None) -> None:
        self._entries: dict[str, CatalogEntry] = {}
        self._alias: dict[str, str] = {}
        for e in entries:
            if e.repo_id in self._entries:
                raise PolicyViolation(f"duplicate repo_id {e.repo_id!r} in catalog")
            self._entries[e.repo_id] = e
        for repo_id, names in sorted((aliases or {}).items()):
            if repo_id not in self._entries:
                raise PolicyViolation(f"alias target {repo_id!r} not in catalog")
            for n in sorted(set(names)):
                self._add_alias(n, repo_id)

    def _add_alias(self, name: str, repo_id: str) -> None:
        key = name.strip().lower()
        if not key:
            return
        prev = self._alias.get(key)
        if prev is not None and prev != repo_id:
            raise PolicyViolation(f"alias {name!r} is ambiguous: {prev!r} vs {repo_id!r}")
        self._alias[key] = repo_id

    @classmethod
    def from_catalog_document(cls, doc: Mapping[str, Any]) -> "ProviderCatalog":
        entries = [CatalogEntry.from_dict(r) for r in doc["repositories"]]
        aliases: dict[str, list[str]] = {}
        for r in doc["repositories"]:
            names = [r["repo_id"], r["source_url"], _slug_from_url(r["source_url"])]
            if r.get("display_name"):
                names.append(r["display_name"])
            if r.get("upstream_slug"):
                names.append(r["upstream_slug"])
            for u in r.get("former_urls", []):
                names.extend([u, _slug_from_url(u)])
            aliases[r["repo_id"]] = names
        return cls(entries, aliases)

    def resolve(self, name: str) -> CatalogEntry:
        if name in self._entries:
            return self._entries[name]
        repo_id = self._alias.get(name.strip().lower())
        if repo_id is None:
            raise PolicyViolation(f"provider {name!r} is not in the repository catalog")
        return self._entries[repo_id]

    def get(self, repo_id: str) -> CatalogEntry:
        return self._entries[repo_id]

    def entries(self) -> tuple[CatalogEntry, ...]:
        return tuple(self._entries[k] for k in sorted(self._entries))


def provider_is_license_approved(entry: CatalogEntry) -> bool:
    return entry.executable and entry.license_decision in APPROVED_LICENSE_DECISIONS \
        and entry.track is not Track.ARCHIVE_ONLY


class CapabilityRegistry:
    """In-memory capability registry. Iteration order is always ``capability_id`` sorted."""

    def __init__(self, catalog: ProviderCatalog) -> None:
        self._catalog = catalog
        self._caps: dict[str, Capability] = {}

    @property
    def catalog(self) -> ProviderCatalog:
        return self._catalog

    def register(self, cap: Capability) -> Capability:
        """Validate ``cap`` against catalog policy; store it with canonical provider ids."""
        if cap.capability_id in self._caps:
            raise InvariantViolation(f"duplicate capability_id {cap.capability_id!r}")
        entries = [self._catalog.resolve(p) for p in cap.provider_repo_ids]
        canonical = tuple(sorted({e.repo_id for e in entries}))
        if len(canonical) != len(cap.provider_repo_ids):
            raise InvariantViolation(f"{cap.capability_id}: provider aliases resolve to the same repository")
        archived = sorted(e.repo_id for e in entries if e.track is Track.ARCHIVE_ONLY)
        if archived and cap.execution_status is not ExecutionStatus.ARCHIVE_ONLY_NEVER_EXECUTABLE:
            raise PolicyViolation(
                f"{cap.capability_id}: archive-only providers {archived} can never be registered as executable "
                f"(execution_status must be 'archive_only_never_executable')")
        if archived and cap.allowed_objectives:
            raise PolicyViolation(f"{cap.capability_id}: archive-only records may not declare routable objectives")
        if cap.execution_status is ExecutionStatus.ENABLED:
            if cap.evidence_status is not EvidenceStatus.VERIFIED:
                raise PolicyViolation(f"{cap.capability_id}: execution enabled requires evidence VERIFIED")
            blocked = sorted(e.repo_id for e in entries if not provider_is_license_approved(e))
            if blocked:
                raise PolicyViolation(
                    f"{cap.capability_id}: execution enabled requires approved license decision and "
                    f"executable=true in the catalog for {blocked}")
        if canonical != cap.provider_repo_ids:
            cap = Capability.from_dict({**cap.to_dict(), "provider_repo_ids": list(canonical)})
        self._caps[cap.capability_id] = cap
        return cap

    def register_all(self, caps: Iterable[Capability]) -> None:
        for c in sorted(caps, key=lambda c: c.capability_id):
            self.register(c)

    def get(self, capability_id: str) -> Capability:
        return self._caps[capability_id]

    def capabilities(self) -> tuple[Capability, ...]:
        return tuple(self._caps[k] for k in sorted(self._caps))

    def __len__(self) -> int:
        return len(self._caps)

    def providers(self) -> dict[str, tuple[str, ...]]:
        """Canonical repo_id -> capability ids it serves (one provider, many capabilities)."""
        out: dict[str, list[str]] = {}
        for c in self.capabilities():
            for r in c.provider_repo_ids:
                out.setdefault(r, []).append(c.capability_id)
        return {k: tuple(v) for k, v in sorted(out.items())}

    def equivalence_classes(self) -> dict[str, tuple[str, ...]]:
        out: dict[str, list[str]] = {}
        for c in self.capabilities():
            out.setdefault(c.equivalence_class, []).append(c.capability_id)
        return {k: tuple(v) for k, v in sorted(out.items())}

    def provider_entries(self, cap: Capability) -> tuple[CatalogEntry, ...]:
        return tuple(self._catalog.get(r) for r in cap.provider_repo_ids)

    def digest(self) -> str:
        """Digest over capabilities and the catalog facts routing depends on."""
        used = sorted({r for c in self.capabilities() for r in c.provider_repo_ids})
        facts = [{"repo_id": r, "track": self._catalog.get(r).track.value,
                  "executable": self._catalog.get(r).executable,
                  "license_decision": self._catalog.get(r).license_decision} for r in used]
        return digest_of({"capabilities": [c.to_dict() for c in self.capabilities()], "providers": facts})
