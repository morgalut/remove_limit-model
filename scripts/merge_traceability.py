#!/usr/bin/env python3
"""Merge per-stage test-id declarations into configs/requirements/traceability.json.

Stage agents work in parallel and must not all write the shared traceability matrix, so each one
declares its acceptance ids in ``docs/stages/SXX/test_ids.json``:

    {"sxx_tests": {"SXX-T01": "description", ...},
     "requirement_mappings": {"R-04": ["SXX-T01"], ...}}

This script merges them centrally and then checks the invariant every stage's traceability test
asserts: the declared ids and the ids mapped from requirements are the same set.

    python3 scripts/merge_traceability.py [--check]

``--check`` verifies without writing, and exits non-zero if a merge would change anything or if the
result would be inconsistent. Offline, stdlib only.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACEABILITY = ROOT / "configs" / "requirements" / "traceability.json"
STAGE_KEY = re.compile(r"^s(\d\d)_tests$")
ID_PATTERN = re.compile(r"^S(\d\d)-T\d{2}$")


def stage_order(key: str) -> tuple[int, str]:
    m = STAGE_KEY.match(key)
    return (int(m.group(1)), key) if m else (-1, key)


def load_declarations() -> dict[str, dict]:
    """Read every docs/stages/SXX/test_ids.json."""
    out: dict[str, dict] = {}
    for path in sorted((ROOT / "docs" / "stages").glob("S*/test_ids.json")):
        stage = path.parent.name
        body = json.loads(path.read_text(encoding="utf-8"))
        key = f"{stage.lower()}_tests"
        if key not in body:
            raise SystemExit(f"{path}: expected a {key!r} block")
        for test_id in body[key]:
            m = ID_PATTERN.match(test_id)
            if not m or f"S{m.group(1)}" != stage:
                raise SystemExit(f"{path}: id {test_id!r} does not belong to {stage}")
        out[stage] = body
    return out


def merge(write: bool) -> int:
    tr = json.loads(TRACEABILITY.read_text(encoding="utf-8"),
                    object_pairs_hook=collections.OrderedDict)
    original = json.dumps(tr, sort_keys=True)
    known_requirements = {r["id"] for r in tr["requirements"]}
    declarations = load_declarations()

    for stage, body in declarations.items():
        key = f"{stage.lower()}_tests"
        tr[key] = collections.OrderedDict(sorted(body[key].items()))
        for requirement_id, ids in (body.get("requirement_mappings") or {}).items():
            if requirement_id not in known_requirements:
                raise SystemExit(f"{stage}: unknown requirement id {requirement_id!r}; "
                                 f"use one of {sorted(known_requirements)}")
            row = next(r for r in tr["requirements"] if r["id"] == requirement_id)
            for test_id in ids:
                if test_id not in row["test_ids"]:
                    row["test_ids"].append(test_id)

    # Stable ordering: schema_version, requirements, then stage blocks in numeric order.
    ordered = collections.OrderedDict()
    ordered["schema_version"] = tr["schema_version"]
    ordered["requirements"] = tr["requirements"]
    for key in sorted((k for k in tr if STAGE_KEY.match(k)), key=stage_order):
        ordered[key] = tr[key]
    for key in tr:
        if key not in ordered:
            ordered[key] = tr[key]

    all_stage_keys = {f"s{n:02d}_tests" for n in range(15)}
    pending = all_stage_keys - {f"{st.lower()}_tests" for st in declarations}
    problems = check_consistency(ordered, pending=pending)
    changed = json.dumps(ordered, sort_keys=True) != original

    if problems:
        for p in problems:
            print(f"INCONSISTENT: {p}", file=sys.stderr)
        return 1
    if write and changed:
        TRACEABILITY.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
        print(f"merged {len(declarations)} stage declaration(s) into {TRACEABILITY.relative_to(ROOT)}")
    elif write:
        print("already up to date")
    else:
        print("would change traceability.json" if changed else "no change needed")
    return 1 if (changed and not write) else 0


def check_consistency(tr: dict, *, pending: set[str] | None = None) -> list[str]:
    """Declared ids and requirement-mapped ids must be the same set, per stage.

    ``pending`` names stage keys that have no declaration file yet — a stage still being built, or
    one whose ids were referenced by a requirement before it existed. Those are reported as pending
    rather than as contradictions, because the matrix has carried some of them since S00. A stage
    that *does* declare ids is always checked strictly.
    """
    pending = pending or set()
    problems = []
    mapped: dict[str, set[str]] = collections.defaultdict(set)
    for row in tr["requirements"]:
        if not row["test_ids"]:
            problems.append(f"requirement {row['id']} has no test ids")
        for test_id in row["test_ids"]:
            m = ID_PATTERN.match(test_id)
            if not m:
                problems.append(f"requirement {row['id']} references malformed id {test_id!r}")
                continue
            mapped[f"s{m.group(1)}_tests"].add(test_id)
    for key, ids in sorted(mapped.items()):
        declared = set(tr.get(key, {}))
        if not declared:
            if key in pending:
                print(f"PENDING: {key} is referenced by requirements but is not built yet "
                      f"({len(ids)} id(s): {sorted(ids)})", file=sys.stderr)
            else:
                problems.append(f"{key} is referenced by requirements but declares nothing")
            continue
        if ids - declared:
            problems.append(f"{key}: mapped but not declared: {sorted(ids - declared)}")
        if declared - ids:
            problems.append(f"{key}: declared but not mapped to any requirement: {sorted(declared - ids)}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify without writing")
    args = ap.parse_args(argv)
    return merge(write=not args.check)


if __name__ == "__main__":
    raise SystemExit(main())
