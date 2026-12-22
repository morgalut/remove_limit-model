# Offline restore runbook

For an operator with **no network, no prior context and no access to this repository's history**.
Everything below runs from the release package itself plus a Python 3.12 interpreter.

Read `LIMITATIONS.md` next to this file before you promise anyone a working system: the current
package is marked `unreleasable`, and section 7 explains exactly what that means.

---

## 0 · What you were handed

| Thing | What it is |
|---|---|
| `release.tar.gz` (or a release directory) | The package. Every file in it is listed in `release_manifest.json` with its SHA-256. |
| `release.tar.gz.sha256` | Sidecar hash of the archive. Checked automatically on restore. |
| `release.key` | The 32-byte local **integrity key** (mode 0600). It is *not* a publishing identity: see step 3. |

If you do not have the key, you can still restore, but you cannot detect a swapped manifest. Say so
in your report; do not describe such a restore as verified.

## 1 · Prepare a clean workspace

```bash
# Nothing here contacts a network. Keep it that way.
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p /srv/restore            # the PARENT directory only
# The restore destination itself must NOT exist; a restore never overwrites.
test ! -e /srv/restore/attempt-1
```

Use a different directory for every attempt. Attempt 2 is `attempt-2`, never a re-run into
`attempt-1`: originals, backups and evidence are never overwritten in this system.

## 2 · Restore with no upstream access

```bash
cd /path/to/llm-optimizer            # the source checkout, or the restored core wheel
python3 scripts/release/build_release.py drill \
    --source /media/release/release.tar.gz \
    --dest   /srv/restore/attempt-1 \
    --key    /media/release/release.key \
    --report /srv/restore/attempt-1-drill.json
```

Exit code `0` means every mandatory step passed. Exit code `3` means the restore was **refused**:
the destination has been removed and `--report` names the failing step. Exit `4` means the restore
verified but the package is blocked (for example by an incomplete licence checklist).

The drill blocks this process's sockets and DNS while it runs, and proves it by attempting both and
requiring both to fail. That is a tripwire, not a sandbox. To produce reviewer-grade evidence,
repeat the command inside a network namespace with no egress:

```bash
unshare -rn python3 scripts/release/build_release.py drill --source ... --dest /srv/restore/attempt-2 ...
```

That namespace form is the one to quote in a review. It has been exercised on the development host
and works there; if `unshare -rn` is unavailable to you, say so in your report rather than presenting
the in-process run as equivalent.

## 3 · What "signed" does and does not mean here

The manifest is covered by **HMAC-SHA256 with a local key** (`integrity.algorithm: "hmac-sha256"`,
`is_asymmetric_signature: false`). Anyone who can verify it can also forge it. It detects accidental
corruption and casual tampering by someone without the key. It does **not** prove who built the
package. Owner decision **D-22** (asymmetric offline signing) is open; until it is closed, never
write "signed by the project" in a report. Write "covered by the HMAC integrity placeholder".

## 4 · Checking the restore by hand

```bash
cd /srv/restore/attempt-1
python3 - <<'PY'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("release_manifest.json").read_text())
bad = [f["path"] for f in m["files"]
       if hashlib.sha256(pathlib.Path(f["path"]).read_bytes()).hexdigest() != f["sha256"]]
listed = {f["path"] for f in m["files"]} | {"release_manifest.json"}
extra = [str(p) for p in pathlib.Path(".").rglob("*")
         if p.is_file() and str(p) not in listed and not str(p).startswith("restored/")]
print("modified:", bad, "\nextra:", extra, "\nstatus:", m["release_status"], m["release_blockers"])
PY
```

Any output in `modified` or `extra` means the tree does not match the manifest. Stop and report it;
do not "fix" the manifest.

## 5 · Database

The package ships a consistent SQLite copy made with the sqlite3 online backup API. The drill
restores it to `restored/db/`, runs `PRAGMA integrity_check` (which must print `ok`), then takes a
fresh backup of the restored file and checks that too. By hand:

```bash
sqlite3 restored/db/registry.sqlite3 'PRAGMA integrity_check;'   # expect: ok
sqlite3 restored/db/registry.sqlite3 'SELECT count(*) FROM schema_version;'
```

**RPO.** The package records `recovery.db_backup_taken_at`. Everything written after that instant is
gone: there is no WAL or journal in the package. If that field is absent, the package states no RPO
and you must not claim one.

**RTO.** The drill records `rto_seconds`, measured wall-clock. It covers unpack, hashing, the
database restore and the checks — not operator decision time, and not the time to copy the archive
off its medium.

## 6 · Archive-only research sources

`sources/archive_only/` holds refusal-direction / abliteration research, preserved as **readable
source only**. The restore refuses any package that marks these installable, importable or
executable, that ships a wheel, `.pth`, `.egg-link`, `.dist-info` or `entry_points.txt` inside that
area, or that puts the area on an import path.

Do not `pip install` anything from there. Do not add it to `PYTHONPATH`. Their licence decisions are
`pending`, several are AGPL-3.0, and no workflow in this system removes a model safeguard.

## 7 · If the package is marked `unreleasable`

Read `release_blockers` in the manifest. Today the expected blockers are:

* `license_checklist_incomplete` — every catalog licence decision is `pending` (owner decision
  **D-05**). Automation is barred from recording that decision, so no code path can clear this.
* `security_checklist_incomplete` — at minimum `asymmetric_signature` is pending (**D-22**).

You can still restore and verify such a package. You may **not** install from it, execute anything
in it, or redistribute it. `distribution.redistribution_claimed` is `false` and that is deliberate.

## 8 · Rollback

The restore only ever writes inside the new destination and re-verifies that the package is
byte-identical afterwards (`rollback_safety`). So rolling back is:

```bash
rm -rf /srv/restore/attempt-1       # the failed attempt; nothing else was touched
```

Your previous working directory, database and artifact store are untouched by a drill. If you have
already pointed a live system at a restored database, roll back by pointing it at the previous file;
never by editing the restored one.

## 9 · What to put in your report

Record, for each attempt: the command you ran, its exit code, the drill report path, `rto_seconds`,
the `rpo` block, the status of every step (including every `NOT_RUN` and why), and every blocker.
A step you did not run is `NOT_RUN` — never a pass. If you could not verify something, say
`BLOCKED` and name the decision or artefact you are waiting on.
