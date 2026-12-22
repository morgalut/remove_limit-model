# Stage S07 / Round 1 — Independent Review

## 1. Existing evidence

Reviewed the S07 analysis and implementation reports, evaluation/domain source, policy file,
`tests/unit/test_s07_evaluation_gate.py`, S07 evidence, AGENTS.md, and the S07 specification
block. The implementation was introduced by `5d48d7f`; review was performed against current
HEAD `889d0488c8f...`. No source or test files were changed.

## 2. Requirements and assumptions

S07 must compare baseline and candidate under equal protocol, fail closed on critical safety
events or insufficient evidence, keep holdout data unavailable to optimization, record raw
evidence, and prevent silent policy relaxation. Its gate asks for an accepted evaluation spec
and reproducible fixture results; actual benchmark performance is explicitly later work.

## 3. Technical review

The code enforces protocol identity, paired-task requirements, contamination/evidence checks,
minimum samples, safety critical-event rejection, holdout vault roles, write-once sealing,
policy floors, and the separation between evaluator PASS and promotion approval. The policy
currently has `margin_approval_status: proposed_pending_owner_approval`; the implementation
therefore correctly prevents a shipped policy from producing a promotable PASS.

The tests are synthetic fixtures, not model or benchmark execution. Contamination detection is
lexical rather than semantic, and the sandbox path is not exercised by this S07 suite. Those
limitations do not become claims of benchmark or security validation.

## 4. Test and command results

Commands actually run:

| Command | Exit | Result |
|---|---:|---|
| `python3 -m unittest tests.performance.test_s06_scheduler tests.unit.test_s07_evaluation_gate tests.integration.test_s08_candidates` | 0 | 131 tests, OK |
| `python3 -m unittest discover -s tests -t .` | 0 | 794 tests, OK |
| `git rev-parse HEAD` | 0 | `889d0488c8f...` |

The S07 evidence maps S07-T01–S07-T06 to 51 passing tests, and the live run confirms the
scoped suite remains green. No benchmark, model execution, or owner acceptance was observed.

## 5. Findings

* **HIGH — owner-decision blocker:** the shipped policy’s safety margin is pending owner
  approval. This is correctly fail-closed, but means the evaluation specification is not yet
  accepted for release and the gate cannot PASS.
* **MEDIUM — evidence scope:** all observed results are deterministic/synthetic fixtures;
  there is no actual baseline/candidate benchmark or licensed dataset evidence in this stage.
  This is consistent with the specification’s “actual benchmark performance measured later,”
  but must remain a prerequisite for later promotion.
* **LOW — coverage limitation:** the sandbox and optional network namespace behavior are not
  exercised by the S07 acceptance suite; no containment claim is made here.

No defect was found in the exercised fail-closed paths, and no unrelated files were modified.

## 6. Required follow-up

Obtain and record the owner decision for the safety margin and evaluation acceptance. Later,
run the evaluator with approved, provenance-recorded data and real baseline/candidate outputs;
exercise the sandbox separately before relying on it for untrusted execution.

## 7. Gate decision

**BLOCKED.** S07-T01–S07-T06 pass as fixture tests, but owner acceptance of the shipped policy
is missing. The gate is therefore blocked rather than promoted or marked PASS.
