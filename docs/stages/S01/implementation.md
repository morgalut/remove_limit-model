# Stage S01 / Round 1 — Implementation

Stage: **S01 — Repository acquisition and disaster-proof preservation**. Role: implementation.

## 1. Existing evidence
- Base commit `5d48d7f`; this round's change is in the working tree.
- No `evidence/S00/gate.json`. Delivered under ADR-009.
- Evidence: `evidence/S01/commands.json`, `evidence/S01/tests.json`,
  `evidence/S01/unittest-verbose.log`.
- **No repository was acquired.** There is no per-repo manifest and no `preservation_report.json` in
  `manifests/repositories/`, and this report claims none. Every figure below comes from throw-away local
  Git fixtures.

## 2. Requirements and assumptions
Implements FR-01, R-01, R-04, R-08 and NFR-02 for the preservation service, under acceptance ids
S01-T01 … S01-T06. Owner decisions D-03, D-04, D-05 and D-20 remain open.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing decisions are partial-then-rename publication, a
write-once bundle hash sidecar, closure recorded at the pinned commit without fetching, and never
executing preserved code.

## 4. Proposed implementation
As planned. Shared file touched additively: `configs/requirements/traceability.json` (the `s01_tests`
block and S01 ids on existing requirement rows).

## 5. Actual results

### Change summary

| Area | Files | Lines |
|---|---|---|
| Preservation | `service.py` (583), `git_adapter.py` (291), `restore.py` (92), `__init__.py` (14) | 980 |
| Port / domain | `ports/repository.py` (109), `domain/catalog.py` (59) | 168 |
| Schema | `schemas/source_revision.json` | 120 |
| Scripts | `scripts/preserve/acquire.py` (99), `scripts/preserve/restore.py` (60) | 159 |
| Tests | `tests/recovery/test_s01_preservation.py` (327), `tests/recovery/s01_fixtures.py` (77) | 404 |

The service, adapter, scripts and fixtures were written by an earlier agent in this project; the fixture
file was the last thing it wrote before being cut off, with no test file to use it. This round added the
acceptance suite that uses those fixtures, the traceability mapping and the evidence.

### Commands actually executed
From `evidence/S01/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, `network_mode: offline`):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.recovery.test_s01_preservation` | 0 |
| `python3 -m unittest discover -s tests -t .` | **1** (one failure, outside this stage — finding F-1) |

No `git clone`, `git fetch` or `ls-remote` against any network host was run by this stage.

### Tests passed / failed / skipped
**25 tests, 25 passed, 0 failed, 0 skipped.** The whole suite is skipped if the `git` CLI is absent, so a
machine without git reports SKIPPED rather than a false pass.

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S01-T01 | PASS | 2 | **42 entries unique**; archive-only entries non-executable |
| S01-T02 | PASS | 7 | **source revision pins**; no-overwrite; corrupt bundle detected; disk floor |
| S01-T03 | PASS | 5 | **local fixture restore succeeds** after the upstream is deleted |
| S01-T04 | PASS | 4 | **incomplete closure fails closed** (LFS, submodules) |
| S01-T05 | PASS | 6 | denied network; nothing executed; **per-repo report, never fabricated evidence** |
| S01-T06 | PASS | 1 | traceability |

Reviewer-named cases from the spec, and where each is covered:

| Spec case | Test |
|---|---|
| fixtures with branches, tags, submodules, LFS pointers | `s01_fixtures.make_upstream` (main + dev, annotated + lightweight tags, gitlink, pointer file) |
| delete fixture upstream and restore from bundle | `test_restore_after_the_upstream_is_deleted` |
| corrupt hashes | `test_corrupt_bundle_is_detected_on_reverification`, `test_restore_refuses_a_corrupt_bundle` |
| missing LFS | `test_lfs_pointers_are_recorded_as_incomplete` |
| broken submodule | `test_submodules_are_recorded_as_incomplete` (url points at `example.invalid`, never fetched) |
| interrupted acquisition | `test_disk_floor_blocks_without_attempting`; partial-then-rename asserted by `test_a_different_origin_for_the_same_id_is_refused` |
| no overwrite | `test_restore_never_overwrites_an_existing_destination`, `test_a_different_origin_for_the_same_id_is_refused` |
| denied network | `test_remote_urls_are_refused_offline`, `test_the_adapter_itself_refuses_remote_urls_offline` |

### Measured metrics vs targets
From fixtures, not from real repositories.

| Metric | Target | Measured |
|---|---|---|
| Catalog size / unique ids / unique urls | 42 / 42 / 42 | **42 / 42 / 42** |
| Archive-only entries, all non-executable | 9 | **9**, all `executable: false` |
| Restore reproduces the pinned commit | exact | **exact**, plus matching tree-snapshot digest |
| Preserved hooks executed | 0 | **0** (marker file never created, asserted 4×) |
| Report statuses for 3 fixtures | READY / INCOMPLETE_CLOSURE / BLOCKED | **1 / 1 / 1** |
| Commit claimed for a blocked repo | none | **null** |
| Real repositories acquired by this stage | n/a | **0** |

## 6. Review findings and fixes
**F-12 · HIGH · the parallel clone is not preservation, and is in the wrong place.** A sibling session is
cloning the catalog into `src/llm_optimizer/vendor/` (22 of 42 at the time of writing). Those clones have
no manifest, no bundle, no refs snapshot and no recorded hash, so they satisfy none of FR-01, R-01 or R-08
— a lost upstream would still be a lost repository. They also make archive-only code importable, which is
why [S00-T04] fails. The owner has agreed to relocate the tree to `vendor/` at the repository root once
the clone completes; relocation alone does **not** produce preservation evidence, and `acquire.py` should
afterwards be run per repository (with approval) so the manifests exist. Recorded, not fixed here:
deleting or moving another session's in-flight 2 GB clone is a destructive cross-stage action.

**F-13 · MEDIUM · two different `IntegrityError` classes exist.**
`ports.repository.IntegrityError(RepositoryError)` and `domain.model_artifact.IntegrityError(DomainError)`
share a name but are unrelated types, so `except IntegrityError` catches only one of them depending on the
import. I hit this writing the S01 tests — the wrong import made four tests fail against correct code.
The product code is consistent today, but a future caller handling both subsystems will get this wrong.
Recommend one shared type, or a rename. Not changed here: `ports/` and `domain/` are shared files and this
would be a non-additive change outside S01's scope.

**F-14 · LOW · `git-lfs` is absent, so no LFS repository can ever reach READY.** Each is preserved as
source and marked `INCOMPLETE_CLOSURE`. That is honest, but it means the S01 gate's "READY per repo" can
never be all-READY on this host. Owner decision D-04.

**F-15 · INFO · one defective test import was mine** (the `IntegrityError` above). No product code changed.

## 7. Gate decision
**BLOCKED — pending independent review and, more importantly, pending actual acquisition.**
`evidence/S01/gate.json` is intentionally absent.

Against this stage's gate ("Preservation report per repo with READY/BLOCKED, never fabricated clone
evidence"):
- The report *mechanism* is implemented and verified on fixtures, including NOT_RUN rows and
  no-commit-for-blocked.
- **The report for the real 42 repositories does not exist**, because no repository has been acquired
  through this service. The stage therefore cannot pass on substance, only on mechanism.
- F-12 must be resolved first: relocate the mis-placed clone, then run `scripts/preserve/acquire.py` per
  repository with recorded owner approval, then regenerate the report.
- The repository-wide suite is red because of F-1/F-12.
