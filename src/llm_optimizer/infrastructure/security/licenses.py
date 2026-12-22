"""License scanner, observed inventory and CycloneDX 1.5 SBOM (spec section 06).

READ-ONLY: the scanner only opens files for reading, never follows symlinks, never imports or
executes anything from scanned trees, and caps bytes read per file. Classification is a simple
keyword heuristic that yields *observed* SPDX candidates; it never produces a decision. Every
decision defaults to ``pending``; unknown blocks packaging and execution.

Usage (offline)::

    python3 -m llm_optimizer.infrastructure.security.licenses inventory \
        --vendor vendor --catalog manifests/repositories/catalog.json \
        --out-inventory licenses/observed_inventory.json --out-sbom sbom/sources.cdx.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...domain.canonical import digest_of
from ...domain.license import LicenseDecision, ObservedLicense, requires_legal_review
from .integrity import sha256_file

LICENSE_NAME = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE|UNLICENSE|COPYRIGHT)([._-].*)?$", re.I)
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".tox", ".venv", "venv"}
MAX_READ = 512 * 1024

# Ordered heuristics: (spdx id, all-of regexes, none-of regexes)
_RULES: list[tuple[str, list[str], list[str]]] = [
    ("AGPL-3.0", [r"GNU AFFERO GENERAL PUBLIC LICENSE", r"Version 3"], []),
    ("LGPL-3.0", [r"GNU LESSER GENERAL PUBLIC LICENSE", r"Version 3"], []),
    ("LGPL-2.1", [r"GNU LESSER GENERAL PUBLIC LICENSE", r"Version 2\.1"], []),
    ("GPL-3.0", [r"GNU GENERAL PUBLIC LICENSE", r"Version 3"], [r"GNU (AFFERO|LESSER) GENERAL PUBLIC LICENSE"]),
    ("GPL-2.0", [r"GNU GENERAL PUBLIC LICENSE", r"Version 2"], [r"GNU (AFFERO|LESSER) GENERAL PUBLIC LICENSE", r"Version 3"]),
    ("Apache-2.0", [r"Apache License", r"Version 2\.0"], []),
    ("MPL-2.0", [r"Mozilla Public License,? (Version|v\.?) ?2\.0"], []),
    ("MIT", [r"Permission is hereby granted, free of charge, to any person obtaining"], []),
    ("ISC", [r"Permission to use, copy, modify, and(/or)? distribute this software for any purpose with or without fee"], []),
    ("BSD-3-Clause", [r"Redistribution and use in source and binary forms", r"(Neither the name|names of its contributors)"], []),
    ("BSD-2-Clause", [r"Redistribution and use in source and binary forms"], [r"(Neither the name|names of its contributors)"]),
    ("Unlicense", [r"This is free and unencumbered software released into the public domain"], []),
    ("CC-BY-NC-4.0", [r"Attribution-NonCommercial 4\.0"], []),
    ("CC-BY-4.0", [r"Creative Commons Attribution 4\.0 International"], [r"NonCommercial"]),
]


def classify_text(text: str) -> tuple[str, ...]:
    """Heuristic SPDX candidates found in a license text (observed evidence, not a decision)."""
    norm = re.sub(r"\s+", " ", text)
    found = []
    for spdx, need, forbid in _RULES:
        if all(re.search(p, norm, re.I) for p in need) and not any(re.search(p, norm, re.I) for p in forbid):
            found.append(spdx)
    return tuple(sorted(set(found))) or ("NOASSERTION",)


def _is_license_path(rel_parts: tuple[str, ...]) -> bool:
    name = rel_parts[-1]
    if LICENSE_NAME.match(name):
        return True
    return any(p.upper() in {"LICENSES", "LICENCES"} for p in rel_parts[:-1])


def scan_tree(root: Path, *, max_files: int = 5000) -> tuple[list[ObservedLicense], bool]:
    """Return (observations, truncated). Never follows symlinks."""
    root = Path(root)
    out: list[ObservedLicense] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = p.relative_to(root)
            if not _is_license_path(rel.parts) or p.is_symlink() or not p.is_file():
                continue
            if len(out) >= max_files:
                truncated = True
                break
            with open(p, "rb") as fh:
                head = fh.read(MAX_READ)
            out.append(ObservedLicense(path=rel.as_posix(), sha256=sha256_file(p), size_bytes=p.stat().st_size,
                                       spdx_candidates=classify_text(head.decode("utf-8", errors="replace"))))
        if truncated:
            break
    return out, truncated


class LicenseScanner:
    """Adapter for ports.license.LicenseScannerPort."""

    def scan(self, root: Path) -> list[ObservedLicense]:
        return scan_tree(root)[0]


def top_level_candidates(obs: list[ObservedLicense]) -> tuple[str, ...]:
    top = [o for o in obs if "/" not in o.path]
    ids = {s for o in top for s in o.spdx_candidates if s != "NOASSERTION"}
    return tuple(sorted(ids)) or ("NOASSERTION",)


def _git_head(repo: Path) -> str | None:
    """Resolve HEAD by reading files only (no git execution). None if not resolvable."""
    gitdir = repo / ".git"
    if gitdir.is_file():  # worktree pointer
        m = re.match(r"gitdir:\s*(.+)", gitdir.read_text(encoding="utf-8", errors="replace").strip())
        if not m:
            return None
        gitdir = (repo / m.group(1)).resolve()
    if not gitdir.is_dir():
        gitdir = repo if (repo / "HEAD").is_file() and (repo / "objects").is_dir() else None  # bare
        if gitdir is None:
            return None
    try:
        head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if re.fullmatch(r"[0-9a-f]{40}", head):
        return head
    m = re.match(r"ref:\s*(\S+)", head)
    if not m:
        return None
    ref = m.group(1)
    ref_file = gitdir / ref
    if ref_file.is_file():
        val = ref_file.read_text(encoding="utf-8").strip()
        return val if re.fullmatch(r"[0-9a-f]{40}", val) else None
    packed = gitdir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                return parts[0]
    return None


def build_inventory(vendor_root: Path, catalog: list[dict[str, Any]], *, partial_note: str | None = None) -> dict[str, Any]:
    repos = []
    present = 0
    for entry in sorted(catalog, key=lambda e: e["repo_id"]):
        rid = entry["repo_id"]
        d = Path(vendor_root) / rid
        row: dict[str, Any] = {
            "repo_id": rid, "track": entry["track"], "catalog_observed_license": entry["observed_license"],
            "license_decision": LicenseDecision.pending(rid).status.value,
            "present": d.is_dir(), "head_commit": None, "license_files": [], "scan_truncated": False,
            "observed_spdx_candidates": [], "matches_catalog": None, "legal_review_required": True,
        }
        if d.is_dir():
            present += 1
            obs, truncated = scan_tree(d)
            cands = top_level_candidates(obs)
            row.update(head_commit=_git_head(d), license_files=[o.to_dict() for o in obs], scan_truncated=truncated,
                       observed_spdx_candidates=list(cands),
                       matches_catalog=bool(set(cands) & set(re.findall(r"[A-Za-z0-9.+-]+", entry["observed_license"]))),
                       legal_review_required=requires_legal_review(list(cands)))
        repos.append(row)
    body = {
        "schema_version": 1,
        "kind": "observed_license_inventory",
        "evidence": "observed",
        "warning": ("Heuristic observations only. No license decision is made here; every decision remains "
                    "'pending' until an authorized reviewer records it. Unknown blocks packaging and execution. "
                    "Model/dataset licenses are not inferred from software licenses."),
        "vendor_root": str(vendor_root),
        "catalog_size": len(catalog),
        "repos_present": present,
        "partial": present < len(catalog) or partial_note is not None,
        "partial_note": partial_note,
        "repositories": repos,
    }
    body["inventory_digest"] = digest_of(body)
    return body


def _purl_github(source_url: str, commit: str | None) -> str | None:
    m = re.match(r"https://github\.com/([^/]+)/([^/]+?)(\.git)?$", source_url)
    if not m:
        return None
    return f"pkg:github/{m.group(1).lower()}/{m.group(2).lower()}" + (f"@{commit}" if commit else "")


def cyclonedx_sbom(components: list[dict[str, Any]], *, serial_seed: str, timestamp: str | None = None,
                   subject: str = "llm-optimizer-sources") -> dict[str, Any]:
    """CycloneDX 1.5 JSON. ``components`` items: name, version, type, purl?, hashes{alg:hex}?,
    licenses(list of SPDX ids, observed)?, vcs_url?, properties{}?. Deterministic serial from seed."""
    out_components = []
    for c in sorted(components, key=lambda c: (c["name"], c.get("version") or "")):
        comp: dict[str, Any] = {"type": c.get("type", "library"), "bom-ref": c.get("bom_ref") or c["name"],
                                "name": c["name"]}
        if c.get("version"):
            comp["version"] = c["version"]
        if c.get("purl"):
            comp["purl"] = c["purl"]
        if c.get("hashes"):
            comp["hashes"] = [{"alg": alg, "content": hx} for alg, hx in sorted(c["hashes"].items())]
        lic = [s for s in c.get("licenses", []) if s and s != "NOASSERTION"]
        if lic:
            comp["licenses"] = [{"license": {"id": s}} for s in lic]
        if c.get("vcs_url"):
            comp["externalReferences"] = [{"type": "vcs", "url": c["vcs_url"]}]
        props = {"llmopt:license_evidence": "observed-heuristic", "llmopt:license_decision": "pending"}
        props.update(c.get("properties", {}))
        comp["properties"] = [{"name": k, "value": str(v)} for k, v in sorted(props.items())]
        out_components.append(comp)
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, 'llmopt-sbom:' + serial_seed)}",
        "version": 1,
        "metadata": {
            "timestamp": timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "tools": {"components": [{"type": "application", "name": "llm-optimizer-license-scanner", "version": "0.0.1"}]},
            "component": {"type": "application", "bom-ref": subject, "name": subject},
        },
        "components": out_components,
    }


def sbom_from_inventory(inventory: dict[str, Any], catalog: list[dict[str, Any]], *, timestamp: str | None = None) -> dict[str, Any]:
    by_id = {e["repo_id"]: e for e in catalog}
    comps = []
    for row in inventory["repositories"]:
        if not row["present"]:
            continue
        e = by_id[row["repo_id"]]
        props = {"llmopt:track": row["track"], "llmopt:catalog_observed_license": row["catalog_observed_license"],
                 "llmopt:legal_review_required": str(row["legal_review_required"]).lower(),
                 "llmopt:license_file_count": len(row["license_files"])}
        for i, lf in enumerate(row["license_files"][:20]):
            props[f"llmopt:license_file:{i:02d}"] = f"{lf['path']} sha256:{lf['sha256']}"
        comps.append({"name": row["repo_id"], "version": row["head_commit"], "type": "library",
                      "bom_ref": f"repo:{row['repo_id']}", "purl": _purl_github(e["source_url"], row["head_commit"]),
                      "licenses": row["observed_spdx_candidates"], "vcs_url": e["source_url"], "properties": props})
    return cyclonedx_sbom(comps, serial_seed=inventory["inventory_digest"], timestamp=timestamp)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="licenses")
    sub = ap.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("inventory", help="read-only scan of vendor/<repo_id>/ trees")
    inv.add_argument("--vendor", required=True)
    inv.add_argument("--catalog", required=True)
    inv.add_argument("--out-inventory", required=True)
    inv.add_argument("--out-sbom", required=True)
    inv.add_argument("--partial-note", default=None)
    args = ap.parse_args(argv)
    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))["repositories"]
    inventory = build_inventory(Path(args.vendor), catalog, partial_note=args.partial_note)
    sbom = sbom_from_inventory(inventory, catalog)
    for path, doc in ((args.out_inventory, inventory), (args.out_sbom, sbom)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    print(json.dumps({"repos_present": inventory["repos_present"], "catalog_size": inventory["catalog_size"],
                      "partial": inventory["partial"], "inventory_digest": inventory["inventory_digest"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
