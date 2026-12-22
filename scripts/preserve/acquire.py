#!/usr/bin/env python3
"""S01 online acquisition of catalog repositories (spec section 06).

Network use is explicit: ``--online`` is required, and only the catalog's https://github.com URLs are
contacted (git transport only; no pip/HF). Owner approval is recorded in evidence/S01/commands.json.
Resumable: repositories already READY/INCOMPLETE_CLOSURE are re-verified and skipped.

    python3 scripts/preserve/acquire.py --online [--only REPO_ID ...] [--disk-floor-gb 10]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.domain.catalog import load_catalog  # noqa: E402
from llm_optimizer.infrastructure.preservation import GitSubprocessAdapter, PreservationService  # noqa: E402
from llm_optimizer.infrastructure.preservation.service import GiB, now_iso  # noqa: E402
from llm_optimizer.infrastructure.schema_validation import load_schema  # noqa: E402

# Largest repositories go last so a disk-floor stop affects the fewest repos.
LAST = ["mlflow__mlflow", "vllm-project__vllm", "ray-project__ray", "pytorch__pytorch"]


def ordered(entries):
    head = [e for e in entries if e.repo_id not in LAST]
    tail = sorted((e for e in entries if e.repo_id in LAST), key=lambda e: LAST.index(e.repo_id))
    return head + tail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--online", action="store_true", help="explicitly allow https git transport to catalog URLs")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--disk-floor-gb", type=float, default=10.0)
    ap.add_argument("--log", default=None, help="append log lines to this file")
    args = ap.parse_args(argv)
    if not args.online:
        print("refusing to run without --online (acquisition contacts upstream; spec section 06)", file=sys.stderr)
        return 2
    root = Path(args.root).resolve()
    logf = open(args.log, "a", encoding="utf-8") if args.log else None

    def log(msg: str) -> None:
        line = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} {msg}"
        print(line, flush=True)
        if logf:
            logf.write(line + "\n")
            logf.flush()

    catalog_path = root / "manifests/repositories/catalog.json"
    entries = load_catalog(catalog_path)
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))["repositories"]
    former = {r["repo_id"]: r.get("former_urls", []) for r in raw}
    for e in entries:  # allowlist: catalog URLs must be https://github.com/
        if not e.source_url.startswith("https://github.com/"):
            log(f"catalog URL not allow-listed: {e.repo_id} {e.source_url}")
            return 1
    if args.only:
        unknown = set(args.only) - {e.repo_id for e in entries}
        if unknown:
            log(f"unknown repo ids: {sorted(unknown)}")
            return 2
    todo = ordered([e for e in entries if not args.only or e.repo_id in args.only])

    svc = PreservationService(
        GitSubprocessAdapter(offline=False), root,
        schema=load_schema(root / "schemas", "source_revision"),
        disk_floor_bytes=int(args.disk_floor_gb * GiB),
        attempts_dir=root / "evidence/S01/attempts",
        log=log,
    )
    started = now_iso()
    free_before = shutil.disk_usage("/").free
    log(f"S01 acquisition start: {len(todo)} repos, free={free_before} bytes, floor={svc.disk_floor} bytes")
    results = svc.acquire_all(todo, former)
    free_after = shutil.disk_usage("/").free
    run = {"started_at": started, "finished_at": now_iso(), "free_bytes_before": free_before,
           "free_bytes_after": free_after, "disk_floor_bytes": svc.disk_floor,
           "repos_attempted": [e.repo_id for e in todo], "git": svc.port.version(),
           "network_scope": "git https transport to catalog source_url only (owner-approved)"}
    report = svc.build_report(entries, results, run=run)
    path = svc.write_report(report)
    log(f"S01 acquisition done: counts={report['counts']} free_after={free_after} report={path}")
    if logf:
        logf.close()
    return 0 if all(r["status"] != "BLOCKED" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
