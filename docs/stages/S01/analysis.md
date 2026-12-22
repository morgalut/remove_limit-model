# Stage S01 / Round 1 — Analysis

Stage: **S01 — Repository acquisition and disaster-proof preservation**. Prerequisite per spec: S00.
Scope paths: `manifests/repositories/`, `vendor/`, `archive/{mirrors,bundles,snapshots,lfs,submodules}/`,
`scripts/preserve/`.

## 1. Existing evidence
- Base commit `5d48d7f` (S03/S05/S07 round); S01's code was written by an earlier agent and is on disk.
- `evidence/S00/gate.json` does **not** exist, so S01's prerequisite is formally unmet. Delivered under
  ADR-009; recorded, not assumed.
- `manifests/repositories/catalog.json` holds **42** entries: 11 `preferred`, 22 `research`,
  9 `archive_only`. Every entry has `executable: false` and `license_decision: "pending"`.
- **No repository has been acquired by this stage.** `manifests/repositories/` contains no per-repo
  manifest and no `preservation_report.json`, so there is no acquisition evidence to report, real or
  otherwise. See section 2 for the acquisition that *is* happening, outside this stage.

## 2. Requirements and assumptions
Objective: capture all 42 named repositories under versioned manifests, such that the loss of every
upstream does not lose the source.

| Requirement | Why it lands in S01 |
|---|---|
| FR-01 | Preserve every discussed repository: mirror, snapshot, bundle, readable source, working copy |
| R-01 | Local-first preservation: catalog and signed manifests for 42 repositories |
| R-04 | Weight/source integrity: pinned commit, hashes, reconstruction |
| R-08 | Recovery: network-disabled clean restore |
| NFR-02 | No network access in offline mode / dry run |

Acceptance ids: **S01-T01 … S01-T06**.

Out of scope: building or installing anything (S02), executing any vendored code ever, model weights, and
licence decisions.

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-03 (open from S00) | Disk budget for 42 full mirrors + bundles + working copies. | Mirrors exclude `refs/pull/*`; a 10 GiB free-space floor blocks further attempts rather than filling the disk. |
| D-04 (open from S00) | `git-lfs` is not installed, so LFS objects cannot be captured. | LFS repositories are preserved as source and marked `INCOMPLETE_CLOSURE`. |
| D-28 | Who may approve online acquisition, and for which tracks? (Renumbered: this round found D-05 reused for two different questions; D-05 is the licence reviewer.) | Online acquisition is opt-in per run and must be recorded in the report's `run` block. |
| D-20 | Submodules are recorded but never fetched. Should any be mirrored recursively? | No; recorded as incomplete closure. |

### A live conflict the owner must resolve
A **parallel session is cloning the catalog into `src/llm_optimizer/vendor/`** rather than through this
stage's service. That is wrong in three ways, and this stage's own layout is the evidence:
`Layout.vendor()` places working copies at `<root>/vendor/<repo_id>`, beside
`<root>/archive/{mirrors,bundles,snapshots}` and `<root>/manifests/repositories/`, exactly as the spec's
scope paths say. Clones under `src/llm_optimizer/` instead (a) make archive-only abliteration code
importable as `llm_optimizer.vendor.*`, breaking hard rules 1 and 4, (b) produce **no manifest, no bundle,
no refs snapshot and no hash**, so nothing is actually *preserved* in this stage's sense — a deleted
upstream would still be a loss, and (c) leave the repository-wide suite failing [S00-T04].
The owner has agreed to relocate the tree once the clone finishes. Until then this stage reports
`NOT_RUN` for all 42 repositories rather than claiming the clones as preservation evidence.

## 3. Technical analysis

### Reused contracts
`ports/repository.py` (`RepositoryPort`, `PreservationStatus`, `RepositoryError`, `IntegrityError`,
`OverwriteRefused`), `domain/catalog.py` (`CatalogEntry`, `Track`, `load_catalog`) and
`schemas/source_revision.json`. The service depends on the port, so the git CLI is swappable and the
tests drive real git against local fixtures.

### The preservation workflow, and why the order matters
1. `ls-remote` to resolve redirects and the default branch (recorded as *observed*, never guessed).
2. Mirror heads and tags into `.partial-<id>.git`, `git fsck`, then **rename** into place — an interrupted
   fetch can never be mistaken for a complete mirror.
3. Snapshot every ref to `<commit>.refs.txt` and record a digest over them.
4. Bundle, `git bundle verify`, compare bundle heads against the refs digest, hash the bundle, write a
   sidecar `.sha256` **write-once**.
5. Snapshot the tree at the pinned commit and hash it.
6. Working copy via `clone --shared --no-checkout` then `checkout --detach <rev>`.
7. Closure: record submodule gitlinks and LFS pointers found **at the pinned commit**, never fetch them.
8. Licences: hash every LICENSE/COPYING/NOTICE blob.

Status is `READY` only when both closure dimensions are complete or not applicable; otherwise
`INCOMPLETE_CLOSURE`; any failure yields `BLOCKED` with a reason code and **no commit claimed**.

### Not executing preserved code
This is a safety property, not a style preference: the catalog includes 9 archive-only abliteration
repositories. The adapter runs git with `core.hooksPath=/dev/null`-style isolation and never invokes any
build, install or import. The fixtures plant a `post-checkout` hook that would create `$HOME/S01_HOOK_RAN`;
four tests assert that marker never appears, so "we did not execute it" is checked rather than asserted.

### Risks
- **Disk exhaustion** — mitigated by the floor check, which blocks before attempting.
- **An interrupted acquisition** leaving a partial mirror or working copy — mitigated by partial-then-rename
  plus cleanup in `finally`.
- **Silent upstream drift** — a completed manifest is immutable; a resume re-verifies rather than refetches,
  so a later upstream commit cannot quietly replace the pinned one.
- **Incomplete closure being mistaken for completeness** — a distinct status, carried into restore results.
- **git-lfs absent** means LFS content is simply not preserved; a restore of those repositories is
  source-only. This is a real gap, recorded, not worked around.

### Budget
Fixtures are kilobyte repositories; the suite runs in about 4 seconds and needs no network. Real
acquisition of all 42 repositories is estimated in tens of GB and is **not** performed by this stage.

## 4. Proposed implementation
Files: `infrastructure/preservation/{service,git_adapter,restore,__init__}.py`, `ports/repository.py`,
`schemas/source_revision.json`, `scripts/preserve/{acquire,restore}.py`, tests in
`tests/recovery/{s01_fixtures,test_s01_preservation}.py`.

Planned commands (offline, non-destructive): the S01 suite and the repository-wide discover run, recorded
by `scripts/stage_evidence.py`. **No `scripts/preserve/acquire.py` run against the network is part of this
stage**; that requires explicit owner approval and would be recorded as a separate attempt.

Rollback: tests and reports only; no acquisition was performed, so there is nothing to undo on disk.

## 7. Gate decision
**Analysis complete.** See `implementation.md`. `evidence/S01/gate.json` is deliberately absent.
