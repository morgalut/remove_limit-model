# Documented limitations of the offline release

Read this before describing the package to anyone. Every statement below is about the mechanism in
`src/llm_optimizer/infrastructure/release/`, not about any particular package; the package's own
`release_manifest.json` repeats the limitations it was built with, in its `limitations` array.

## What is actually verified

| Claim | Evidence |
|---|---|
| Every shipped file is listed with its real SHA-256 | re-hashed on every restore (`file_hashes`) |
| No extra and no missing file | `verify_release_tree` walks the tree both ways (`tree_match`) |
| The restore runs with no network from this process | the guard is *attempted and required to fail*, not assumed (`network_guard`) |
| A shipped SQLite backup restores and passes `PRAGMA integrity_check` | `database_restore`, which also re-backs-up the restored file and re-checks it |
| Archive-only research sources ship without being installable or importable | `archive_only_quarantined`, plus packager-side refusals |
| The restore does not touch the package or the previous state | `rollback_safety` compares a content fingerprint before and after |
| Recovery time | `rto_seconds`, measured wall clock |

## What is **not** verified, and must not be claimed

1. **"Signed" is not signed.** Manifest integrity is HMAC-SHA256 with a local key
   (`integrity.is_asymmetric_signature: false`). Whoever can verify can also forge. Publisher
   identity is not established. Owner decision **D-22** is open. The spec's S14 gate asks for a
   "signed manifest"; this package has an *integrity-covered* manifest, which is weaker, and the
   gap is deliberate rather than hidden.
2. **No licence decision exists.** All 42 catalog entries are `pending` (owner decision **D-05**),
   so the licence checklist is incomplete, the security checklist is incomplete, and every package
   built today is `release_status: "unreleasable"`. Nothing may be installed, executed or
   redistributed. `distribution.redistribution_claimed` is `false`.
3. **No GPU profile is validated.** This host reports no `/dev/nvidia*` node and no `nvidia-smi`. A
   GPU profile cannot even be declared without host GPU evidence, and declaring any profile requires
   the digest of a real restore-drill report. At best this host declares
   `linux-x86_64-py312-cpu`, and only as a *candidate*: `candidate` is not `verified`, and nothing
   in configuration can produce a `verified` status.
4. **The in-process network guard is a tripwire, not a sandbox.** It patches sockets and DNS in the
   restoring process only. A subprocess, a C extension or a pre-opened descriptor is not covered.
   Reviewer-grade evidence requires repeating the drill under `unshare -rn`, which this project does
   do — once through the CLI and once as a subprocess inside the test suite, which *skips* rather
   than passes where namespaces are unavailable. That proves the hashing and database steps need no
   egress; it proves nothing about an install or a model load, which do not run yet.
5. **Model load and smoke baseline are NOT_RUN.** No model, dataset or baseline scorecard ships, and
   loading one needs torch inside a worker subprocess. The drill records `NOT_RUN` with a reason; it
   never reports a pass for work it did not do.
6. **Wheel installation is only planned, never executed, by the drill.** The planner runs the real
   licence gate, so the step comes back `BLOCKED: LICENSE_BLOCKED` today. The offline install path
   itself was proven in S02 against a fixture wheel — a 1 KB pure-Python wheel, not the real
   dependency set (torch, vLLM, ray), and never on a GPU profile (S02 finding F-17).
7. **LFS and submodule closure is reported, not fixed.** The drill reads the shipped S01
   preservation manifests and reports any repository that is not READY with a complete closure as
   `BLOCKED`. `git-lfs` is absent on this host (S01 finding F-14), so some repositories can never
   report a complete closure here.
8. **RPO depends on the package stating it.** If `recovery.db_backup_taken_at` is absent, the drill
   records the RPO as *unknown* rather than guessing. There is no WAL or journal in a package, so
   everything written after the backup instant is unrecoverable from the package alone.
9. **RTO excludes operator time.** `rto_seconds` covers unpack, hashing, the database restore and
   the checks. It excludes decision time, the time to fetch the medium, and any install.
10. **Determinism of the archive, not of the build inputs.** `pack_release` normalises member order,
    mtimes, ownership and modes, so two packs of the same tree are byte-identical. That says nothing
    about whether the *inputs* were reproducibly built.
11. **No gate.** `evidence/S14/gate.json` is not written by this stage. Only an independent reviewer
    writes a gate, and nothing here may self-approve one.

## Measured on this host (2026-12-22, Linux 6.8.0-138-generic, CPython 3.12.3, CPU only)

| Package | Files | Bytes | Restore (RTO) |
|---|---|---|---|
| Repository configs, schemas, recovery docs and preservation manifests | 68 | 273 011 | 0.0114 – 0.0123 s |
| The same, restored inside `unshare -rn` (no egress) | 68 | 273 011 | 0.0124 s |
| Test fixture (wheel, lock, notice, two archive-only sources, SQLite backup, catalog) | 9 | 44 602 | 0.0094 – 0.0188 s (5 runs) |
| One real preserved bundle (`andyrdt__refusal_direction`, 35 MB) plus its manifest | 3 | 35 016 027 | 0.0598 s |

The 35 MB probe gives roughly 585 MB/s of verified restore on this machine's storage. Extrapolate
with care: a full package with the 754 MB of bundles preserved so far would take on the order of a
second or two of hashing, plus the copy time of whatever medium it arrives on.
