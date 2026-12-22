# Stage S03 / Round 1 — Implementation

Stage: **S03 — DDD core, immutable CAS and registry**. Role: implementation (not review; no self-approval).

## 1. Existing evidence
- Base commit `147aedb1d9a76d97bf4070f17ad078265c7effd5`. **The S03 change is uncommitted** and lives in
  the working tree; a reviewer must therefore review the working tree or a commit made from it, and the
  commit hash must be filled into `evidence/S03/gate.json` when one exists.
- No prior `gate.json` for S00 or S02 (see `analysis.md` section 1). Delivered under ADR-009.
- Evidence produced by this stage: `evidence/S03/commands.json`, `evidence/S03/tests.json`,
  `evidence/S03/unittest.log`, `evidence/S03/unittest-verbose.log`.

## 2. Requirements and assumptions
Implements FR-05, NFR-01, NFR-03, NFR-05, R-04 and R-08 for the persistence core, under acceptance IDs
S03-T01 … S03-T07. Open owner decisions D-10 … D-13 from `analysis.md` are unchanged and unblocked:
each has a conservative default that fails closed.

## 3. Technical analysis
Unchanged from `analysis.md`. The publish ordering (CAS first, registry second) and the compare-and-swap
pointer are the two load-bearing decisions; both are now covered by executable tests rather than prose.

## 4. Proposed implementation
As planned in `analysis.md` section 4. No scope paths outside the stage were touched except
`configs/requirements/traceability.json`, which is a shared file and was extended **additively** with the
`s03_tests` block and the S03 ids on existing requirement rows.

## 5. Actual results

### Change summary (working tree, on top of `147aedb`)

| Area | Files | Lines |
|---|---|---|
| Domain | `domain/model_artifact.py` (205), `domain/registry.py` (140), `domain/experiments.py` (235) | 580 |
| Ports | `ports/artifact.py` (36), `ports/registry_store.py` (28), `ports/audit.py` (17) | 81 |
| Persistence | `cas.py` (398), `sqlite.py` (456), `migrations.py` (156), `events.py` (122), `reconcile.py` (40), `__init__.py` (1) | 1173 |
| Application | `register_artifact.py` (46), `promote.py` (42), `restore.py` (37) | 125 |
| Schema | `migrations/0001_initial.sql` | 223 |
| Tests | `tests/unit/test_s03_cas_registry.py` (557), `tests/concurrency/test_s03_registry_concurrency.py` (167), `tests/recovery/test_s03_recovery.py` (191), `tests/recovery/s03_crash_helper.py` (62) | 977 |

Three files in this list — `application/register_artifact.py`, `application/promote.py`,
`application/restore.py` — were written by an earlier agent into a directory that was renamed mid-run and
were recovered in this session (see section 6, finding F-2). `register_artifact.py` existed only inside an
agent transcript and was restored from it byte-for-byte; it imports cleanly and is exercised by 20 of the
66 tests below.

### Commands actually executed
Recorded with real exit codes in `evidence/S03/commands.json` (host: Linux 6.8.0-138-generic,
CPython 3.12.3, SQLite 3.45.1, no GPU, `network_mode: offline`).

| Command | Exit |
|---|---|
| `python3 -m unittest tests.unit.test_s03_cas_registry` | 0 |
| `python3 -m unittest tests.concurrency.test_s03_registry_concurrency` | 0 |
| `python3 -m unittest tests.recovery.test_s03_recovery` | 0 |
| `python3 -c "import …persistence.{cas,sqlite,events,reconcile}, …application.{register_artifact,promote,restore}"` | 0 |
| `python3 -m unittest discover -s tests -t .` | **1** (one failure, outside this stage — finding F-1) |

### Tests passed / failed / skipped
66 tests across the three S03 suites, **66 passed, 0 failed, 0 skipped**, every test attributed to a
declared acceptance id (`evidence/S03/tests.json`; the generator asserts that the attributed count equals
the runner's total, so the numbers below cannot drift from the log):

| ID | Status | Tests | Covers |
|---|---|---|---|
| S03-T01 | PASS | 13 | canonical/idempotent import, original untouched, read-only objects, lineage, stdlib-only core |
| S03-T02 | PASS | 7 | corruption detected, quarantined not deleted, integrity failure audited, promotion refused |
| S03-T03 | PASS | 10 | traversal, symlink escape, directory symlink, FIFO, pickle formats and sniffed `.bin`, limits |
| S03-T04 | PASS | 16 | compare-and-swap, stale generation, one winner of 8 concurrent promotions, approval reuse, immutable rows |
| S03-T05 | PASS | 10 | real crash before/after publish, orphan cleanup with grace period, mid-transaction rollback, retry adoption |
| S03-T06 | PASS | 8 | hash-chained append-only audit, tamper detection, at-least-once outbox with dedup, migration checksums, backup integrity |
| S03-T07 | PASS | 2 | declared ids are mapped and implemented; stage scope paths exist |

The crash tests are not simulated: `tests/recovery/s03_crash_helper.py` runs as a subprocess and is killed
with `os._exit(9)` at a chosen fault point, so no `finally` block or atexit hook can tidy up. A control
case runs the same helper with no fault and asserts the clean outcome, which proves the crash states are
caused by the fault and not by the fixture.

### Measured metrics vs targets
| Metric | Target | Measured |
|---|---|---|
| S03 suite runtime | fast enough for every commit | 66 tests in **4.6 s** |
| Concurrent promotion winners | exactly 1 of 8 | 1 of 8, pointer generation 1 → 2 |
| Audit chain verification after concurrent writes | no problems | `verify_audit_chain() == []` |
| Post-crash database consistency | `ok` | `PRAGMA integrity_check` → `ok` |
| Core third-party imports | 0 | 0 in authored modules |

No metric here is extrapolated; each is the assertion of a named test in the log.

## 6. Review findings and fixes
Findings raised by this implementation, for the independent reviewer. These are **not** self-approved.

**F-1 · HIGH · `src/llm_optimizer/vendor/` — preserved sources placed inside the core package.**
While this stage was being written, a parallel session began cloning the catalog's repositories into
`src/llm_optimizer/vendor/` (547 MB and growing at 09:33 local; `git clone … EasyEdit.git` observed live).
That path breaks two hard rules: everything under `src/llm_optimizer/` must be stdlib-only (rule 1), and
archive-only abliteration repositories must never be importable (rule 4) — yet
`llm_optimizer.vendor.obliteratus.app` is importable today and imports `torch`. The spec places these at
`vendor/` in the **repository root** (S01 scope paths), not under `src/`.
Reproduction: `python3 -m unittest discover -s tests -t .` → `[S00-T04] test_static_imports` fails with
`src/llm_optimizer/vendor/obliteratus/app.py: imports torch`.
Status: **RESOLVED on 2026-12-22.** While the clone was still running it was deliberately not fixed
here: moving another session's in-flight tree is a destructive cross-stage action, so the guard test was
left failing rather than relaxed, and the S03 purity test was scoped to authored modules so that
[S00-T04] alone owns the layout rule and the violation was reported exactly once.
Fix: with the owner's approval, once the parallel clone had stopped (33 of 42 repositories, 4.66 GB, all
33 verified to have a valid `HEAD`), the tree was moved to `vendor/` at the repository root — the path
the spec's S01 scope names. The move was a same-filesystem rename, byte-identical (4 661 317 246 bytes
before and after), and nothing was deleted.
Verification: `llm_optimizer.vendor` is no longer importable (`ModuleNotFoundError`), no file under
`src/` imports torch, and the repository-wide suite is green — **352 tests, exit 0**, with [S00-T04]
passing. Note that relocation restores the hard rules but produces **no preservation evidence**: the
tree is 33 raw working copies with no manifest, bundle, refs snapshot or hash. See S01 finding F-12.

**F-2 · MEDIUM · three application services were orphaned by a mid-run directory rename — recovered.**
The project directory was renamed from `llm_optimiztch` to `llm-optimizer` while agents were writing.
`promote.py`, `restore.py` and four `infrastructure/persistence/` modules were left in the old directory,
and `application/register_artifact.py` reached no directory at all. All seven are now in place and import
cleanly; `register_artifact.py` was reconstructed from the agent transcript's heredoc.
Status: fixed. Residual risk: the old directory `/home/mor/Desktop/llm_optimiztch` still holds stale
copies of `promote.py` and `restore.py` and should be deleted once the owner confirms.

**F-3 · LOW · S03 is delivered against unmet prerequisites.** The spec requires S00 and S02 gates before
S03. Neither gate file exists, and S02 is itself incomplete. ADR-009 authorises parallel delivery, so this
is recorded, not worked around. A reviewer should confirm the conflict is acceptable to the owner before
any PASS, per AGENTS.md ("record the conflict in your stage report").

**F-4 · INFO · a schema CHECK constraint caught a defective test fixture, not product code.**
The first crash-helper insert violated `artifacts.file_count >= 1`. The fixture was corrected; the
constraint behaved as intended. Noted because it is evidence the schema constraints are live.

## 7. Gate decision
**BLOCKED — pending independent review.** This stage may not pass its own gate (AGENTS.md rule 6), and
`evidence/S03/gate.json` is intentionally absent until a reviewer writes it.

Unmet acceptance items for the gate as the spec words it ("Unit, concurrency and recovery fixtures pass;
baseline immutable; no pointer to incomplete artifact"):
- All three fixture suites pass and both named invariants are covered by passing tests (S03-T04, S03-T05).
- The repository-wide suite is **green** (352 tests, exit 0) since F-1 was resolved on 2026-12-22.
- The change is **uncommitted**, so there is no reviewed commit hash yet; the spec requires implementation
  and review to run on the same committed revision.

Next-stage prerequisites: S04 and S05 already build on these contracts in the working tree; neither needs
anything further from S03. Owner approval was given for F-1 (now resolved) and is still required for
deleting the stale `llm_optimiztch` directory.
