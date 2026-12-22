# Stage S04 / Round 1 — Independent Review

Reviewer: reviewer 2 of 5. Reviewed revision: `889d0488c8c8f37e73570cf214744f5c81e7b113`.

## 1. Existing evidence

- Scope reviewed: `configs/capabilities/`, `src/llm_optimizer/domain/capability.py`,
  `src/llm_optimizer/domain/objective.py`, `src/llm_optimizer/application/route.py`, the three
  capability/route schemas, and S04 unit/contract tests.
- The current repository is clean at the reviewed commit. Prior S04 evidence records commit
  `a3d4e1d...` with a dirty tree (`evidence/S04/commands.json:10-16`), so it is historical only.
- The prior report correctly states that all 18 shipped contracts are PROPOSED and
  `disabled_until_verified` (`docs/stages/S04/analysis.md:10-13`). No executable model support is
  claimed.
- `evidence/S03/gate.json` is absent, and `evidence/S04/gate.json` was absent before this review.

## 2. Requirements and assumptions

- Reviewed S04-T01 through S04-T08 against deterministic routing, duplicate suppression, explanation
  of blocked/skipped methods, archive-only refusal, schema validation, and the section 17 gate.
- Provider execution, acquisition, and license approval are explicitly out of scope for this stage.
- A disabled inventory is accepted as fail-closed evidence, not as evidence that any provider runs.

## 3. Technical analysis

- The router and domain contracts enforce closed objectives, canonical provider/alias handling,
  archive-only refusal, deterministic route traces, equivalence-class deduplication, and reasoned
  blocked/skipped outcomes. The passing contract tests cover the required synthetic cases.
- The shipped state is intentionally inert: S04-T07's zero-runnable result is appropriate while
  contracts are PROPOSED and disabled. It must not be described as verified provider support.
- The unresolved prerequisite is material: S04 requires S03, but no independent S03 gate exists.
  ADR-009/parallel delivery does not override the explicit rule that an unresolved prerequisite blocks
  a gate.

## 4. Proposed implementation

- No source correction was necessary or made. The next implementation action should be evidence and
  approval handling only: bind the evidence to the reviewed commit and resolve S03 before enabling
  any contract.

## 5. Actual results

Commands actually run from the repository root, offline:

| Command | Exit | Result |
|---|---:|---|
| `python3 -m unittest tests.unit.test_s03_cas_registry tests.concurrency.test_s03_registry_concurrency tests.recovery.test_s03_recovery tests.unit.test_s04_router tests.contract.test_s04_capability_contracts tests.unit.test_s05_keys_dag tests.concurrency.test_s05_singleflight` | 0 | 167 tests passed |
| `python3 -m unittest discover -s tests -t .` | 0 | 794 tests passed |
| `git rev-parse HEAD` | 0 | `889d0488c8c8f37e73570cf214744f5c81e7b113` |
| `git status --short` | 0 | clean |

The current rerun independently covers the S04 suites; the historical S04 evidence reports 51/51
acceptance tests passing. No provider was executed and no network or external action was used.

## 6. Review findings and fixes

1. **BLOCKER — S03 prerequisite gate is absent.** `docs/stages/S04/analysis.md:9` records that
   `evidence/S03/gate.json` does not exist. Reproduction: `test -e evidence/S03/gate.json` returns
   false. Impact: S04 cannot pass under section 17, even though its own tests pass. Recommendation:
   complete the independent S03 review and gate first. Fix: none made.

2. **HIGH — historical evidence is stale for the reviewed commit.** `evidence/S04/commands.json:10-16`
   names `a3d4e1d...` and a dirty tree, not current `889d048...`/clean. Reproduction: compare the
   file with `git rev-parse HEAD` and `git status --short`. Impact: the prior evidence is not a
   same-commit proof. The current rerun passed; evidence should be regenerated before a future PASS.

3. **MEDIUM — verification ownership and benign-goal policy remain open.** D-24 and D-25 are listed
   as owner decisions in `docs/stages/S04/analysis.md:30-34`. Reproduction: inspect that table. Impact:
   the fail-closed disabled state is safe, but no contract may be enabled or behavior objective
   treated as approved until these decisions and their evidence requirements are recorded.

4. **LOW — current inventory is intentionally inert.** All shipped contracts remain PROPOSED and
   disabled, so the router has no live-provider execution evidence (`docs/stages/S04/analysis.md:10-13`).
   This is not a defect; it is a limitation that must remain explicit in downstream reports.

No source defect was found that justified a scoped correction.

## 7. Gate decision

**BLOCKED.** S04-T01 through S04-T08 are supported by the rerun and historical acceptance mapping,
but the S03 prerequisite gate is absent and D-24/D-25 remain unresolved. No runnable capability is
claimed. `next_stage_allowed` is false.
