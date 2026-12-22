#!/usr/bin/env python3
"""S14 offline release builder, verifier and restore drill (spec section 17).

Offline only: this script reads local files, hashes them, writes a release tree and restores it.
It never contacts a network, never executes vendored or preserved code, and never writes a gate.

    # 1. describe what should ship (edit the plan afterwards; nothing is guessed for you)
    python3 scripts/release/build_release.py self-plan --out /tmp/plan.json

    # 2. build the package (add --pack to also write a deterministic .tar.gz + .sha256 sidecar)
    python3 scripts/release/build_release.py build --plan /tmp/plan.json --out /tmp/rel/r1 \
        --key ~/.config/llm-optimizer/release.key --pack /tmp/rel/r1.tar.gz

    # 3. restore it into a clean, network-disabled directory and record the drill report
    python3 scripts/release/build_release.py drill --source /tmp/rel/r1.tar.gz \
        --dest /tmp/restore/attempt-1 --key ~/.config/llm-optimizer/release.key \
        --report /tmp/restore/attempt-1-drill.json

Exit codes: 0 ok · 2 usage error · 3 refused (fail closed) · 4 verified but blocked
(for example an incomplete licence checklist, which is the expected state today).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.domain.catalog import load_catalog  # noqa: E402
from llm_optimizer.infrastructure.release.packager import (  # noqa: E402
    REQUIRED_SECURITY_CHECKS,
    Component,
    DeclaredProfile,
    ReleaseError,
    ReleaseRefused,
    UnsupportedProfile,
    build_release,
    pack_release,
    read_manifest,
    verify_manifest_document,
    verify_release_tree,
)
from llm_optimizer.infrastructure.release.restore_drill import (  # noqa: E402
    RestoreRefused,
    run_restore_drill,
)
from llm_optimizer.infrastructure.security.integrity import load_key  # noqa: E402

CATALOG = ROOT / "manifests" / "repositories" / "catalog.json"

DEFAULT_LIMITATIONS = [
    "No repository has been preserved through the S01 preservation service, so this package ships "
    "no mirror, bundle or recorded hash for any of the 42 catalog repositories.",
    "Manifest integrity is the HMAC-SHA256 placeholder with a local key, not an asymmetric "
    "signature: it does not prove who built this package (owner decision D-22).",
    "Every catalog licence decision is pending (owner decision D-05), so nothing in this package "
    "may be installed, executed or redistributed.",
    "No GPU profile is validated: this host reports no GPU evidence, so only a CPU profile can be "
    "declared, and only with its own restore-drill evidence.",
    "No model, dataset or benchmark baseline ships, so the restore drill's model-load and "
    "smoke-baseline steps are NOT_RUN rather than passes.",
]


def _plan_from_repository() -> dict:
    """A starter plan built only from files that really exist in this repository."""
    components = []

    def add(kind: str, path: Path, dest: str) -> None:
        if path.is_file():
            components.append({"kind": kind, "source": str(path), "dest": dest})

    add("config", CATALOG, "config/catalog.json")
    add("config", ROOT / "configs" / "profiles" / "profiles.json", "config/profiles.json")
    add("config", ROOT / "configs" / "policies" / "quality-safety-v1.json",
        "config/quality-safety-v1.json")
    add("config", ROOT / "configs" / "requirements" / "traceability.json", "config/traceability.json")
    for schema in sorted((ROOT / "schemas").glob("*.json")):
        add("config", schema, f"config/schemas/{schema.name}")
    for doc in sorted((ROOT / "docs" / "recovery").glob("*.md")):
        add("doc", doc, f"docs/recovery/{doc.name}")
    add("sbom", ROOT / "sbom" / "sources.cdx.json", "sbom/sources.cdx.json")
    add("notice", ROOT / "third_party_notices" / "NOTICE.txt", "notices/NOTICE.txt")
    for manifest in sorted((ROOT / "manifests" / "repositories").glob("*.json")):
        if manifest.name != "catalog.json":
            add("preservation_manifest", manifest, f"sources/manifests/{manifest.name}")
    return {
        "release_id": "llm-optimizer-0.0.1",
        "version": "0.0.1",
        "limitations": DEFAULT_LIMITATIONS,
        "components": components,
        "declared_profiles": [],
        "unsupported_profiles": [
            {"profile_id": "linux-x86_64-py312-cuda", "reason": "no GPU evidence on this host"},
            {"profile_id": "linux-x86_64-py312-rocm", "reason": "no GPU evidence on this host"},
            {"profile_id": "macos-arm64-py312-metal", "reason": "not this host; never validated"},
            {"profile_id": "wsl2-x86_64-py312-cuda", "reason": "not this host; never validated"},
        ],
        "security_checks": {name: "pending" for name in REQUIRED_SECURITY_CHECKS},
        "recovery": {"db_backup_taken_at": None},
        "license_decisions": {},
        "_note": ("A starter plan. No wheel, wheelhouse, bundle, model or dataset is listed, "
                  "because none has been produced yet. Declaring a profile requires the digest of a "
                  "real restore-drill report in declared_profiles[].restore_evidence."),
    }


def cmd_self_plan(args: argparse.Namespace) -> int:
    plan = _plan_from_repository()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} with {len(plan['components'])} component(s); edit it before building")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    key = load_key(Path(args.key)) if args.key else None
    try:
        manifest = build_release(
            release_id=plan["release_id"],
            version=plan["version"],
            out_dir=Path(args.out),
            components=[Component(c["kind"], Path(c["source"]), c["dest"]) for c in plan["components"]],
            catalog=load_catalog(Path(args.catalog)),
            declared_profiles=[DeclaredProfile(**p) for p in plan.get("declared_profiles", [])],
            unsupported_profiles=[UnsupportedProfile(**p) for p in plan.get("unsupported_profiles", [])],
            license_decisions=plan.get("license_decisions") or {},
            security_checks=plan.get("security_checks") or {},
            limitations=plan["limitations"],
            recovery=plan.get("recovery") or {},
            source_commit=args.source_commit,
            key=key,
            require_releasable=args.require_releasable,
        )
    except ReleaseRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    print(json.dumps({"release_id": manifest["release_id"], "files": manifest["file_count"],
                      "bytes": manifest["total_bytes"], "status": manifest["release_status"],
                      "blockers": manifest["release_blockers"],
                      "manifest_digest": manifest["manifest_digest"]}, indent=2))
    if args.pack:
        digest = pack_release(Path(args.out), Path(args.pack))
        print(f"archive {args.pack} sha256:{digest}")
    return 0 if manifest["release_status"] == "releasable" else 4


def cmd_verify(args: argparse.Namespace) -> int:
    release = Path(args.release)
    manifest = read_manifest(release)
    key = load_key(Path(args.key)) if args.key else None
    try:
        verify_manifest_document(manifest, key)
    except ReleaseError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    issues = verify_release_tree(release, manifest)
    if issues:
        print("REFUSED: " + "\n          ".join(issues), file=sys.stderr)
        return 3
    print(json.dumps({"release_id": manifest["release_id"], "files": manifest["file_count"],
                      "integrity": manifest["integrity"]["algorithm"],
                      "key_verified": key is not None,
                      "status": manifest["release_status"],
                      "blockers": manifest["release_blockers"]}, indent=2))
    return 0 if manifest["release_status"] == "releasable" else 4


def cmd_drill(args: argparse.Namespace) -> int:
    key = load_key(Path(args.key)) if args.key else None
    try:
        report = run_restore_drill(Path(args.source), Path(args.dest), key=key,
                                   expect_release_id=args.expect_release_id)
    except RestoreRefused as exc:
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(exc.report.to_dict(), indent=2) + "\n",
                                         encoding="utf-8")
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report.status, "release_id": report.release_id,
                      "release_status": report.release_status,
                      "rto_seconds": report.rto_seconds, "rpo": report.rpo,
                      "files_verified": report.files_verified,
                      "steps": {s.name: s.status for s in report.steps},
                      "drill_digest": report.digest()}, indent=2))
    return 0 if report.status == "PASS" else 4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("self-plan", help="write a starter plan from this repository's real files")
    sp.add_argument("--out", required=True)
    sp.set_defaults(func=cmd_self_plan)

    bp = sub.add_parser("build", help="assemble a release directory from a plan")
    bp.add_argument("--plan", required=True)
    bp.add_argument("--out", required=True, help="release directory; must not exist")
    bp.add_argument("--catalog", default=str(CATALOG))
    bp.add_argument("--key", default=None, help="HMAC integrity key file (mode 0600)")
    bp.add_argument("--pack", default=None, help="also write this deterministic .tar.gz")
    bp.add_argument("--source-commit", default=None)
    bp.add_argument("--require-releasable", action="store_true",
                    help="refuse the build unless the licence and security checklists are complete")
    bp.set_defaults(func=cmd_build)

    vp = sub.add_parser("verify", help="re-hash a release directory against its manifest")
    vp.add_argument("--release", required=True)
    vp.add_argument("--key", default=None)
    vp.set_defaults(func=cmd_verify)

    dp = sub.add_parser("drill", help="restore into a clean directory with the network guard active")
    dp.add_argument("--source", required=True, help="release directory or .tar.gz/.zip")
    dp.add_argument("--dest", required=True, help="restore destination; must not exist")
    dp.add_argument("--key", default=None)
    dp.add_argument("--expect-release-id", default=None)
    dp.add_argument("--report", default=None, help="write the drill report JSON here")
    dp.set_defaults(func=cmd_drill)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
