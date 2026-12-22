#!/usr/bin/env python3
"""Generate a stage's evidence files from real test runs (AGENTS.md rule 3: never fabricate evidence).

    python3 scripts/stage_evidence.py S05 tests.unit.test_s05_keys_dag tests.concurrency.test_s05_singleflight

Writes, for stage SXX:
  evidence/SXX/commands.json          every command run, with its real exit code and duration
  evidence/SXX/tests.json             per-acceptance-id pass/fail, derived from the verbose log
  evidence/SXX/unittest-verbose.log   the raw runner output

Acceptance ids come from configs/requirements/traceability.json (key ``sxx_tests``) and are matched to
test classes by the ``[SXX-TNN]`` marker in each class docstring. The script refuses to write if any
executed test cannot be attributed to a declared id, or if the attributed total disagrees with the
runner's own count, so the numbers in the evidence can never drift from the log.

Offline only: it runs the project's own unittest suites and git, nothing else.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_of(rel: str) -> str:
    return "sha256:" + hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def run(cmd: list[str], timeout: int = 900) -> tuple[subprocess.CompletedProcess, float]:
    start = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    return proc, round(time.monotonic() - start, 2)


def class_to_id(stage: str) -> dict[str, str]:
    """Map test class name -> acceptance id, by splitting sources on class boundaries."""
    mapping: dict[str, str] = {}
    for path in (ROOT / "tests").rglob("test_*.py"):
        for block in re.split(r"(?m)^class\s+", path.read_text(encoding="utf-8"))[1:]:
            name = re.match(r"(\w+)", block).group(1)
            head = block.split("\n    def ")[0]
            found = re.search(rf"\[({stage}-T\d\d)\]", head)
            if found:
                mapping[name] = found.group(1)
    return mapping


#: unittest -v writes "<status>" after "... " — on the test's own line, or, when the test METHOD has
#: a docstring, after the docstring on a following line. Reading only the first line and assuming
#: "ok" silently records a failure or a skip as a pass, so the status is never assumed here.
_STATUS = re.compile(r"\.\.\. (ok|FAIL|ERROR|skipped.*|expected failure|unexpected success)\s*$")


def _classify(status: str) -> str:
    if status == "ok" or status == "expected failure":
        return "passed"
    if status in {"FAIL", "ERROR", "unexpected success"}:
        return "failed"
    if status.startswith("skipped"):
        return "skipped"
    raise SystemExit(f"error: unrecognised unittest status {status!r}; refusing to guess")


def parse_verbose(raw: str, mapping: dict[str, str]) -> tuple[dict[str, dict], list[str]]:
    per: dict[str, dict] = {}
    unattributed: list[str] = []
    lines = raw.splitlines()
    for index, line in enumerate(lines):
        m = re.match(r"^(\w+) \(([\w.]+)\.(\w+)\.\w+\)", line)
        if not m:
            continue
        found = _STATUS.search(line)
        if found is None:
            # The status is on a later line, after this method's docstring. Scan forward until a
            # status appears, stopping at the next test so statuses can never be mis-assigned.
            for ahead in lines[index + 1:]:
                if re.match(r"^(\w+) \(([\w.]+)\.(\w+)\.\w+\)", ahead):
                    break
                found = _STATUS.search(ahead)
                if found:
                    break
        if found is None:
            raise SystemExit(f"error: no status found for {m.group(3)}.{m.group(1)}; "
                             f"refusing to record it as a pass")
        tid = mapping.get(m.group(3))
        if tid is None:
            unattributed.append(f"{m.group(3)}.{m.group(1)}")
            continue
        entry = per.setdefault(tid, {"passed": 0, "failed": 0, "skipped": 0, "tests": []})
        entry[_classify(found.group(1).strip())] += 1
        entry["tests"].append(f"{m.group(3)}.{m.group(1)}")
    return per, unattributed


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    stage, modules = argv[0].upper(), argv[1:]
    out = ROOT / "evidence" / stage
    out.mkdir(parents=True, exist_ok=True)

    traceability = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
    declared = traceability.get(f"{stage.lower()}_tests")
    if declared is None:
        print(f"error: traceability.json declares no {stage.lower()}_tests", file=sys.stderr)
        return 2

    verbose, seconds = run([sys.executable, "-m", "unittest", "-v", *modules])
    raw = verbose.stdout + verbose.stderr
    (out / "unittest-verbose.log").write_text(raw, encoding="utf-8")

    per, unattributed = parse_verbose(raw, class_to_id(stage))
    if unattributed:
        print(f"error: tests not attributed to any {stage} acceptance id: {unattributed}", file=sys.stderr)
        return 1

    ran = re.search(r"Ran (\d+) tests in ([\d.]+)s", raw)
    if not ran:
        print("error: could not find the runner's test count in the log", file=sys.stderr)
        return 1
    items = []
    for tid, description in declared.items():
        st = per.get(tid)
        items.append({"id": tid, "description": description,
                      "status": "NOT_RUN" if not st else ("PASS" if st["failed"] == 0 and st["passed"] else "FAIL"),
                      "tests_passed": st["passed"] if st else 0,
                      "tests_failed": st["failed"] if st else 0,
                      "tests_skipped": st["skipped"] if st else 0,
                      "test_names": sorted(st["tests"]) if st else []})
    counted = sum(i["tests_passed"] + i["tests_failed"] + i["tests_skipped"] for i in items)
    if counted != int(ran.group(1)):
        print(f"error: attributed {counted} tests but the runner ran {ran.group(1)}", file=sys.stderr)
        return 1

    (out / "tests.json").write_text(json.dumps({
        "schema_version": 1, "stage_id": stage, "round": 1,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runner": f"python3 -m unittest -v {' '.join(modules)}",
        "exit_code": verbose.returncode,
        "totals": {"ran": int(ran.group(1)), "seconds": float(ran.group(2)),
                   "attributed_to_acceptance_ids": counted,
                   "failed": sum(i["tests_failed"] for i in items),
                   "skipped": sum(i["tests_skipped"] for i in items)},
        "acceptance_items": items,
        "raw_log": f"evidence/{stage}/unittest-verbose.log",
    }, indent=2) + "\n", encoding="utf-8")

    commands = [[sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."]]
    commands += [[sys.executable, "-m", "unittest", m] for m in modules]
    commands += [["git", "rev-parse", "HEAD"], ["git", "status", "--short"]]
    records = []
    for cmd in commands:
        proc, duration = run(cmd)
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        records.append({"command": " ".join(cmd).replace(sys.executable, "python3"),
                        "exit_code": proc.returncode, "duration_seconds": duration, "last_lines": tail})

    head, _ = run(["git", "rev-parse", "HEAD"])
    dirty, _ = run(["git", "status", "--porcelain"])
    import sqlite3

    (out / "commands.json").write_text(json.dumps({
        "schema_version": 1, "stage_id": stage, "round": 1,
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {"os": run(["uname", "-sr"])[0].stdout.strip(),
                 "python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version, "gpu": None},
        "network_mode": "offline",
        "repository_commit": head.stdout.strip(),
        "working_tree_clean": not dirty.stdout.strip(),
        "commands": records,
        "verbose_run_seconds": seconds,
    }, indent=2) + "\n", encoding="utf-8")

    failed = sum(i["tests_failed"] for i in items)
    print(f"{stage}: {ran.group(1)} tests, {failed} failed, {len(items)} acceptance ids -> evidence/{stage}/")
    for i in items:
        print(f"  {i['id']} {i['status']:8} {i['tests_passed']:3} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
