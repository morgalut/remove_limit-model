# Stage S14 / Round 1 — Analysis

Stage: **S14 — Offline release, disaster recovery and maintenance**. Prerequisites per spec: S01, S02,
S12, S13. Scope paths used here: `src/llm_optimizer/infrastructure/release/`, `scripts/release/`,
`docs/recovery/`, `tests/recovery/test_s14_release.py`, `schemas/release_manifest.json`,
`docs/stages/S14/`.

## 1. Existing evidence

- Base commit `9ea28e8` at the start of the round; the repository moved to `429ba6a` while this stage
  was being written (parallel stage agents), and that is the commit recorded in
  `evidence/S14/commands.json`.
- **No prerequisite gate exists.** There is no `evidence/S01/gate.json`, `S02`, `S12` or `S13` gate.
  S12 is not built at all (`scripts/merge_traceability.py --check` reports `s12_tests` as pending).
  Delivered under ADR-009; recorded, not assumed.
- What the prerequisites actually provide, read from the tree rather than from their reports:
  - S01: a preservation service, a restore path, and — new during this round — **44 real preservation
    manifests** in `manifests/repositories/` (17 READY, 23 BLOCKED, 2 INCOMPLETE_CLOSURE) with 754 MB
    of mirrors/bundles under `archive/`. S01's own report (finding F-12) still describes the
    preservation half as open, and `git-lfs` is still absent (F-14).
  - S02: `infrastructure/security/integrity.py` (HMAC placeholder, finding F-16),
    `infrastructure/security/offline.py` (in-process network guard), `build/wheelhouse.py`,
    `build/install_plan.py` (which runs the licence gate), `build/profile.py` and
    `configs/profiles/profiles.json` (5 profiles, 1 candidate on this host, no GPU).
  - S03: `persistence/migrations.py` with `backup_database` and `integrity_check`, which are what a
    database restore has to be verified with.
- **No wheel of this project exists, no worker wheelhouse has been built, no model or dataset has been
  acquired, and no licence decision has been recorded.** Everything this stage can honestly verify is
  therefore about *mechanism*, measured on real files, plus one real preserved bundle.

## 2. Requirements and assumptions

Objective, in the spec's words: *produce a self-contained verifiable package for validated hardware
profiles.* Mandatory test coverage: *verified offline restore for each declared supported profile;
licence and security checklist complete; no unsupported results claimed.* Gate acceptance: *release
package, signed manifest, test log, recovery runbook and documented limitations.*

| Requirement | Why it lands in S14 |
|---|---|
| R-08 | Recovery: network-disabled clean restore with measured RPO/RTO — the core of this stage |
| R-01 | Local-first preservation with catalog and **signed** manifests |
| NFR-02 | No network access in offline mode |
| NFR-03 | Fail-closed policy; nothing self-approves |
| NFR-05 | Machine-readable contracts validate |
| FR-01 / FR-03 | Archive-only research sources are preserved, never auto-enabled |
| R-06 | Reproducibility: a deterministic package and an honest profile claim |

Acceptance ids: **S14-T01 … S14-T07**, declared in `docs/stages/S14/test_ids.json` and merged into
`configs/requirements/traceability.json` by the stage lead.

### Unknowns requiring an owner decision

| ID | Question | Assumption used here |
|---|---|---|
| D-22 (open from S02) | Is HMAC-SHA256 with a local key acceptable for manifest signing, or is an asymmetric signature required? | The manifest is **integrity-covered**, never called "signed". `integrity.is_asymmetric_signature` is `false` and a restore refuses any manifest that claims otherwise. The security checklist keeps `asymmetric_signature` **pending**, so no package can be releasable today. |
| D-05 (open from S00) | Who is the authorised licence reviewer? | Every catalog decision is `pending`, so the licence checklist is incomplete by construction and the release is `unreleasable`. Automation is barred from completing it, and no code path in this stage can. |
| D-28 (open from S01) | Whether preserved manifests record upstream or local provenance | Not this stage's call. The packager ships preservation manifests as data and reports their closure verbatim. |
| New: who signs off a declared profile | A profile may be declared only with the digest of a real restore-drill report, and an accelerator profile additionally needs host GPU evidence. Declaring is mechanical; *verifying* remains a reviewed gate outcome. |

Out of scope: building a project wheel, acquiring models or datasets, executing an offline install
(S02 owns that path), running a smoke baseline (S07/S13), and writing any gate.

## 3. Technical analysis

### Why the restore drill is the load-bearing artefact

A "release package" that nobody has restored is a claim, not evidence. Everything S14 can actually
prove is reachable from one operation: take a package, put it somewhere clean with no network, and
re-derive every property it asserts about itself. So the design puts the manifest first (a complete,
hashed inventory plus explicit checklists) and then makes the drill re-check *all* of it, recording
`PASS`/`FAIL`/`BLOCKED`/`NOT_RUN` per step with a reason.

### Fail-closed ordering

The packager validates every component path and source *before* creating the output directory, so a
refused build writes nothing. The drill stops at the first `FAIL`, removes the destination and raises
`RestoreRefused` carrying the report — a tampered package can never leave a usable tree behind.

### Four independent ways a tampered package is caught

1. Per-file SHA-256 and size against the manifest (catches modification and truncation).
2. A both-ways tree walk (catches missing files *and* extra files the manifest never listed).
3. `manifest_digest` over the canonical manifest body (catches a careless edit).
4. The HMAC cover (catches a forged body whose digest was recomputed, and a manifest signed with
   another key). Only this last one needs the key, which is exactly why its limits are stated.

### Archive-only quarantine, enforced in two places

The catalog has 9 `archive_only` entries (refusal-direction / abliteration research), all
`executable: false`, all `license_decision: pending`, several AGPL-3.0. The packager refuses to place
them anywhere but `sources/archive_only/<repo_id>/`, refuses any other component kind inside that
area, refuses a repo_id not in the catalog, and refuses installer-actionable artefacts there
(`.whl`, `.pth`, `.egg-link`, `.dist-info`, `.egg-info`, `entry_points.txt`). The drill then re-checks
the same invariants on the restored tree, including that the area is not on `sys.path` and that the
manifest does not mark the sources installable, importable or executable.

### Profiles

`configs/profiles/profiles.json` cannot express "verified" by design (S02). S14 adds the matching
release-side rule: a profile is declared supported only with `restore_evidence` (the digest of a real
drill report), and only `cpu` may be declared without GPU evidence. On this host `detect_gpu()`
reports no `/dev/nvidia*` node and no `nvidia-smi`, so the honest maximum is
`linux-x86_64-py312-cpu`, as a candidate.

### Checklists that cannot be faked

`license_checklist` walks the whole catalog and distinguishes `pending` from `missing` (a repository
with no decision at all is worse than one awaiting review, and merging the two would hide a gap).
`security_checklist` has a fixed item list; anything absent is `not_run`, and `complete` requires every
item to be `pass`. With D-22 and D-05 open, both are incomplete, so `release_status` is
`unreleasable` with named blockers, and `build_release(..., require_releasable=True)` refuses.

## 4. Proposed implementation

| Piece | Purpose |
|---|---|
| `infrastructure/release/packager.py` | Component model, path discipline, checklists, profile rules, manifest, deterministic tar.gz, safe extraction, tree verification |
| `infrastructure/release/restore_drill.py` | The 13-step clean-room restore under the network guard, with measured RTO and derived RPO |
| `schemas/release_manifest.json` | Contract for the manifest, using only keywords `infrastructure.schema_validation` supports |
| `scripts/release/build_release.py` | `self-plan` / `build` / `verify` / `drill`, with exit codes 0/2/3/4 |
| `docs/recovery/RUNBOOK.md`, `LIMITATIONS.md` | Operator runbook with no network and no prior context; the limitations a reader must have before repeating any claim |
| `tests/recovery/test_s14_release.py` | S14-T01 … S14-T07 |

No shared file is modified. `configs/requirements/traceability.json` is declared through
`docs/stages/S14/test_ids.json` and merged centrally by the lead.

### Planned failure cases

Path escape, absolute path, Windows path, duplicate dest, nested dest, symlink source, missing source,
reserved manifest name, empty limitations, existing release directory, installable kind outside an
installable area, non-archive-only kind inside the quarantine area, unknown archive-only repo_id,
installer-actionable artefact in the quarantine area, profile without restore evidence, GPU profile
without GPU evidence, duplicate profile, unknown/invalid security checklist item, modified file,
truncated file, missing file, extra file, forged manifest, foreign key, edited field, missing
manifest, manifest claiming an asymmetric signature, manifest enabling archive-only sources, tampered
archive, archive with a symlink member, archive with a path escape, second restore into the same
destination, restore without a key.

## 7. Gate decision

**Not a gate.** This stage writes no `evidence/S14/gate.json`; only an independent reviewer does.
Analysis conclusion: implement the mechanism, declare at most the CPU profile, and mark every package
built today `unreleasable`. The honest release/no-go answer the spec's analysis prompt asks for is
**no-go for distribution, go for restore rehearsal** — the package can be built, verified and
restored, but it may not be installed, executed or redistributed until D-05 and D-22 are closed.
