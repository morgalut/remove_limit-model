# Stage S14 / Round 1 — Independent Review

## 1. Existing evidence

- Reviewed commit: `889d0488c8c8f37e73570cf214744f5c81e7b113`.
- Scope reviewed: release packager, restore drill, release schema, recovery docs, S14 tests and
  evidence.
- Section 17 requires a release package, signed manifest, test log, recovery runbook and documented
  limitations. Mandatory coverage requires verified offline restore for each supported profile,
  complete license/security checklist, and no unsupported results.
- No prerequisite gate exists for S01, S02, S12 or S13.

## 2. Requirements and assumptions

- S14-T01 through S14-T07 are the declared acceptance IDs.
- A restore rehearsal may pass mechanically while distribution remains blocked. The gate must not
  treat an HMAC integrity cover as an asymmetric signature or pending license decisions as approval.
- Archive-only repositories remain source-only and are not treated as installable components.

## 3. Technical analysis

The packager and restore drill are fail-closed: they hash the tree, reject tampering/path escapes,
preserve archive-only quarantine and report unrun steps. The default manifest explicitly sets
`is_asymmetric_signature: false` and `publisher_identity_proven: false`
(`src/llm_optimizer/infrastructure/release/packager.py:419-424`). The license checklist requires
all catalog entries to be approved, and the tests observe 42 pending decisions
(`tests/recovery/test_s14_release.py:754-766`). The release is therefore correctly marked
unreleasable; this is not a passing distribution gate.

## 4. Proposed implementation

No source correction was made. The scoped review output is this report and `evidence/S14/gate.json`.
The restore/recovery tests were rerun without network access or external acquisition.

## 5. Actual results

- `python3 -m unittest tests.recovery.test_s14_release` — exit 0; 64 tests, 0 failures, 0 skips.
- `python3 -m unittest discover -s tests -t .` — exit 0; 794 tests, 0 failures, 0 skips.
- `python3 scripts/merge_traceability.py --check` — exit 0; `no change needed`.
- `git rev-parse HEAD` — exit 0; `889d0488c8c8f37e73570cf214744f5c81e7b113`.
- `git status --short` — exit 0; clean before these review files were created.

The archived `evidence/S14/commands.json:13-14` identifies `a3d4e1d` and a dirty tree, not the
current reviewed revision. The fresh tests verify the refusal and restore mechanisms; they do not
close the license/signature decisions or demonstrate an install/model smoke baseline.

## 6. Review findings and fixes

1. **CRITICAL — no signed manifest or publisher identity exists.**
   `src/llm_optimizer/infrastructure/release/packager.py:419-424` declares a non-asymmetric HMAC
   integrity placeholder and no proven publisher identity. Reproduction: inspect a built manifest,
   or run S14-T01/T03; the implementation refuses a claim of real asymmetric signing. Impact: the
   section-17 signed-manifest gate and definition of done are unmet. Resolve D-22 and implement an
   independently verifiable signing workflow before release approval.

2. **CRITICAL — all 42 license decisions are pending.**
   `tests/recovery/test_s14_release.py:754-766` proves the default checklist is incomplete and has
   zero approved redistributable entries; `:782-795` proves strict release is refused. Reproduction:
   run `python3 -m unittest tests.recovery.test_s14_release`. Impact: the package cannot be
   installed, executed as a distributable release, or redistributed. Resolve D-05 through the
   authorized human review; automation must not fill these decisions.

3. **HIGH — offline installation/model smoke is not demonstrated.**
   `docs/stages/S14/implementation.md:183-188,228-239` records wheel install as blocked by licensing
   and model load/smoke baseline as NOT_RUN. Reproduction: inspect the restore report steps or run
   the recovery suite. Impact: the package is a restore rehearsal, not a verified installable
   product release.

4. **HIGH — prerequisite gates are absent.** `docs/stages/S14/analysis.md:13-18` records missing
   S01/S02/S12/S13 gates. Reproduction: `find evidence -name gate.json` returns no prerequisite
   gate. Impact: release dependency readiness is unproven.

5. **MEDIUM — archived command evidence is stale/misattributed.** `evidence/S14/commands.json:13-14`
   records `a3d4e1d` and a dirty tree, while current HEAD is `889d048` and the current tree was
   clean. Regenerate evidence on the exact reviewed commit.

## 7. Gate decision

**BLOCKED.** Restore/tamper/quarantine mechanisms pass fresh tests and all unresolved conditions are
reported honestly. The release gate cannot pass while the manifest is unsigned, license decisions
are pending, installation/model smoke is not run, and prerequisite gates are absent.

