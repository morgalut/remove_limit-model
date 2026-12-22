# Stage S08 / Round 1 — Independent Review

## 1. Existing evidence

Claude’s S08 analysis and implementation reports were absent. I reconstructed both reports
from commit `9ea28e8`, the actual S08 source/tests, checked-in evidence, AGENTS.md, and the
S08 specification block; they are explicitly labeled reconstructed. Review was performed
against current HEAD `889d0488c8f37e73570cf214744f5c81e7b113`. No source or test files were
changed during review.

## 2. Requirements and assumptions

S08 requires distinct candidates without base overwrite, candidate lineage/evidence/output
manifest, train-only data separation, capability and license checks, deduplication, bounded
worker failure handling, archive-only denial, and at least one supported candidate workflow
where the environment permits. A fake worker proves orchestration contracts only; it does not
prove a real provider, dataset license, or training run.

## 3. Technical review

The implementation validates immutable candidate specs before launch, refuses invalid policy
inputs, executes an injected subprocess worker, verifies base identity after the run, registers
derived artifacts with lineage, writes evidence, bounds OOM/TIMEOUT retries, and rejects
output escapes. The real worker is kept outside core and honestly reports missing heavy
dependencies on this host. Archive-only provider refusal and split/license checks are tested.

## 4. Test and command results

Commands actually run from the repository root:

| Command | Exit | Result |
|---|---:|---|
| `python3 -m unittest tests.performance.test_s06_scheduler tests.unit.test_s07_evaluation_gate tests.integration.test_s08_candidates` | 0 | 131 tests, OK |
| `python3 -m unittest discover -s tests -t .` | 0 | 794 tests, OK |
| `git rev-parse HEAD` | 0 | `889d0488c8f...` |

The checked-in S08 evidence maps S08-T01–S08-T06 to 41 passing tests. The live run confirms
the scoped suite remains green. It includes fake-worker end-to-end tests and real-worker
refusal checks, not successful heavy-library training.

## 5. Findings

* **HIGH — environment/data blocker:** no supported real training provider ran. The real worker
  is dependency/hardware blocked and dataset specifications remain unacquired with no observed
  license approval. The mandatory workflow is therefore not demonstrated with real inputs.
* **MEDIUM — prerequisite blocker:** independent gate files for S04, S06, and S07 are absent
  at review time. S08 contract tests cannot waive those declared prerequisites.
* **LOW — evidence freshness:** checked-in S08 evidence names an older commit; this review’s
  live commands are recorded against current HEAD above.

No scoped correctness defect was found in the exercised contract/failure paths. No unrelated
files were modified.

## 6. Required follow-up

Complete the prerequisite reviews/gates, acquire and approve a permitted dataset, provision the
declared training runtime/hardware, and run a real supported candidate workflow. Record its
candidate catalog, training report, lineage, output manifest, and artifact evidence.

## 7. Gate decision

**BLOCKED.** S08-T01–S08-T04 and S08-T06 pass in the live contract suite, but S08-T05 and the
stage acceptance remain blocked by unavailable real-provider/data prerequisites. The independent
decision is recorded in `evidence/S08/gate.json`; it is not a PASS.
