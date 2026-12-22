#!/usr/bin/env python3
"""Restore a preserved repository from its verified bundle into a NEW destination (offlin

    python3 scripts/preserve/restore.py REPO_ID DEST
    python3 scripts/preserve/restore.py --bundle B --sha256-file B.sha256 --rev REV DEST

Runs under the in-process network guard with the offline Git adapter (local paths only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.infrastructure.preservation import (  # noqa: E402
    GitSubprocessAdapter,
    restore_bundle,
    restore_from_manifest,
)
from llm_optimizer.infrastructure.security.offline import network_disabled  # noqa: E402
from llm_optimizer.ports.repository import RepositoryError  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id", nargs="?")
    ap.add_argument("dest")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--bundle")
    ap.add_argument("--sha256-file")
    ap.add_argument("--rev")
    args = ap.parse_args(argv)
    port = GitSubprocessAdapter(offline=True)
    try:
        with network_disabled():
            if args.bundle:
                if not (args.sha256_file and args.rev):
                    print("--bundle requires --sha256-file and --rev", file=sys.stderr)
                    return 2
                result = restore_bundle(port, Path(args.bundle), Path(args.dest), args.rev,
                                        sha256_file_path=Path(args.sha256_file))
            elif args.repo_id:
                result = restore_from_manifest(port, Path(args.root), args.repo_id, Path(args.dest))
            else:
                ap.print_usage(sys.stderr)
                return 2
    except RepositoryError as exc:
        print(json.dumps({"ok": False, "reason_code": exc.reason_code.value, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps({"ok": True, **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
