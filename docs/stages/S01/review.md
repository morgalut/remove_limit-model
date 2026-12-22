# Stage S01 / Round 1 — Independent Review

## 1. Existing evidence

- Reviewed commit: `889d0488c8c8f37e73570cf214744f5c81e7b113`; working tree was clean before this review.
- Read section 17, S01 analysis/implementation reports, preservation code/scripts, catalog, source-revision schema, S01 evidence, and the committed preservation artifacts.
- Current commands run by this reviewer: full suite exit 0 with 794 tests in 97.308s; targeted S00/S01/S02 suite exit 0 with 95 tests in 22.729s; a stdlib-backed schema check found 42 repository manifests, 42 unique IDs, zero invalid source-revision documents; `git status --porcelain=v1 --untracked-files=all` was clean before review writes.
- Real preservation artifacts exist: 42 per-repository manifests, 42 report entries, mirrors, bundles, snapshots, and vendor working copies. The committed per-manifest status counts are READY 18, INCOMPLETE_CLOSURE 2, BLOCKED 22.

## 2. Requirements and assumptions

- S01 requires an honest per-repository preservation report, 42 unique entries, pinned source revisions, local restore, failed-closure handling, and explicit recording of real acquisition separately from fixture tests.
- Blocked repositories are acceptable as recorded outcomes; they are not evidence of successful preservation. Archive-only entries must remain non-executable.
- The report and each manifest are treated as a single immutable evidence set. A mismatch between them is a release-integrity defect.

## 3. Technical analysis

- The preservation service uses partial-then-rename artifacts, schema validation, bundle/tree hashes, closure inspection, no vendored-code execution, and an explicit `--online` acquisition switch.
- The targeted S01 suite passed 25 tests and covers the required local fixtures, corruption, restore, closure, no-overwrite, denied-network, hook, and report cases.
- The real report contains all 42 IDs and records 12 READY, 1 INCOMPLETE_CLOSURE, and 29 BLOCKED. The per-repository manifests independently validate but disagree with that report for seven repositories: arcee-ai__mergekit, axolotl-ai-cloud__axolotl, hiyouga__llamafactory, huggingface__peft, huggingface__trl, openrlhf__openrlhf, and verl-project__verl. In each case the manifest is READY or INCOMPLETE_CLOSURE while the report says BLOCKED with no commit.
- `evidence/S01/acquire-retry.log` records online Git attempts and the report says `network_scope` is owner-approved, but the committed structured command evidence does not identify the approval record or exact acquisition command. The evidence therefore cannot independently establish the required approval chain.

## 4. Proposed implementation

No source changes were made. Reconcile the report from the exact committed manifests (or regenerate both atomically from one verified run), retain each failed attempt as a separate immutable record, and add an auditable owner-approval reference to the online-acquisition evidence. Re-run the S01 fixture and real-artifact verification after reconciliation.

## 5. Actual results

- `tests.recovery.test_s01_preservation` passed as part of the targeted 95-test run; the full suite passed.
- All 42 per-repository manifests validated against `schemas/source_revision.json`, and IDs are unique.
- The archive-only catalog invariant remains intact in the tested catalog; no archive-only repository was imported by the core source scan.
- No claim is made that the 29 blocked or 2 incomplete-closure repositories are fully preserved.

## 6. Review findings and fixes

- **HIGH — report/manifests are inconsistent.** `manifests/repositories/preservation_report.json` reports 12 READY, 1 INCOMPLETE_CLOSURE, 29 BLOCKED, while the 42 committed manifests report 18 READY, 2 INCOMPLETE_CLOSURE, 22 BLOCKED. Seven named entries disagree, and the report’s blocked entries discard commits that remain in the corresponding manifests. This breaks traceability and makes the aggregate evidence non-authoritative.
- **MEDIUM — online approval is asserted, not independently evidenced.** `scripts/preserve/acquire.py` requires `--online`, and the log records HTTPS acquisition, but the structured evidence only says `network_mode: offline` for recorded commands and does not bind the online run to an owner approval artifact. AGENTS.md requires explicit approval recorded in evidence.
- **MEDIUM — prerequisite gate is absent.** `evidence/S00/gate.json` was missing at the reviewed revision, so S01’s formal S00 prerequisite is unmet even though S01’s own mechanism tests pass.

## 7. Gate decision

**BLOCKED.** S01 has substantial real artifacts and passing mechanism tests, but the aggregate preservation report is inconsistent with the committed manifests and the online approval chain is not independently evidenced. Reconcile those artifacts and obtain/record the prerequisite gate before advancing.
