"""Repository catalog rules (spec sections 04, 08, 09).

Archive-only tools are never registered as executable plugins.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts import Track
from .errors import PolicyViolation

EXPECTED_CATALOG_SIZE = 42


@dataclass(frozen=True)
class CatalogEntry:
    repo_id: str
    source_url: str
    track: Track
    executable: bool
    license_decision: str
    observed_license: str

    def __post_init__(self) -> None:
        if self.track is Track.ARCHIVE_ONLY and self.executable:
            raise PolicyViolation(f"{self.repo_id}: archive-only repositories can never be executable")
        if self.executable and self.license_decision not in {"approved_private_use", "approved_redistribution"}:
            raise PolicyViolation(f"{self.repo_id}: executable requires an approved license decision")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CatalogEntry":
        return cls(
            repo_id=d["repo_id"],
            source_url=d["source_url"],
            track=Track(d["track"]),
            executable=bool(d["executable"]),
            license_decision=d["license_decision"],
            observed_license=d["observed_license"],
        )


def load_catalog(path: Path) -> list[CatalogEntry]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [CatalogEntry.from_dict(r) for r in data["repositories"]]
    ids = [e.repo_id for e in entries]
    if len(set(ids)) != len(ids):
        raise PolicyViolation("duplicate repo_id in catalog")
    urls = [e.source_url.lower() for e in entries]
    if len(set(urls)) != len(urls):
        raise PolicyViolation("duplicate source_url in catalog")
    return entries


def executable_entries(entries: list[CatalogEntry]) -> list[CatalogEntry]:
    return [e for e in entries if e.executable and e.track is not Track.ARCHIVE_ONLY]
