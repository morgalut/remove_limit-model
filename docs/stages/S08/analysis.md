# Stage S08 / Round 1 — Analysis (reconstructed)

This report is reconstructed by the independent reviewer from commit `9ea28e8`, the actual
S08 source/tests, checked-in S08 evidence, AGENTS.md, and the S08 section of the V2.0
specification. Claude’s analysis report was not present. Statements below distinguish observed
implementation/tests from prerequisites or execution that were not observed.

## 1. Existing evidence

The S08 implementation is present in `domain/candidate.py`, `application/generate_candidate.py`,
`infrastructure/adapters/training.py`, `worker-packages/training/run_training.py`, dataset
specifications, schemas, and `tests/integration/test_s08_candidates.py`. Commit `9ea28e8`
describes candidate generation that cannot overwrite its base. The current review revision is
HEAD `889d0488c8f...`. Dataset specs are marked unacquired with null content hashes, and the
real worker reports missing heavy dependencies on this host.

## 2. Requirements and assumptions

S08 requires distinct immutable candidates, lineage to an unchanged base, supported training
providers behind subprocess boundaries, train/dev/holdout separation, license and capability
checks, teacher/data deduplication, bounded OOM/TIMEOUT retry behavior, and archive-only
execution denial. Real training is only claimable when the worker, dependencies, data licenses,
and hardware are available.

## 3. Technical analysis

Observed design choices are: a digest-based immutable `CandidateSpec`; train-only dataset
bindings; pre-worker policy refusal; injected subprocess worker execution; CAS/registry lineage;
post-run base digest verification; output-directory containment; and structured worker result
codes. The core does not import torch or other heavy packages. Fake workers in tests prove the
orchestration contract, while the real GPU worker is intentionally not reported as executed
successfully.

Open blockers are the absent acquired datasets/licensing evidence, missing heavy runtime/GPU,
and formal prerequisite gates for S04/S06/S07. These are not resolved by synthetic workers.

## 4. Proposed implementation (reconstructed from actual code)

The observed implementation covers candidate domain contracts, orchestration, a subprocess
training adapter, a real-worker preflight path, JSON worker schemas, dataset specs, and the S08
integration suite. The implementation does not establish that TRL/PEFT/Unsloth training ran on
real hardware or that any declared dataset was acquired and license-approved.

## 5. Planned/observed test coverage

The actual suite declares S08-T01–S08-T06: candidate contracts and leakage, successful fake
worker generation/lineage/evidence, policy refusals, failure/retry/teardown behavior, honest
real-worker refusal, and traceability. No unobserved test or benchmark is inferred.

## 6. Failure cases and resources

Observed failure cases include base drift, base overwrite attempts, unchanged output, archive-
only provider, missing capability/license, non-train split, unknown estimate, OOM retry,
non-retryable failure, timeout, crash, malformed output, and output escape. Real training
resource requirements and metrics remain unmeasured because the worker preflight is blocked.

## 7. Analysis gate

**Reconstructed analysis; not an approval.** The implementation is testable on CPU with fake
workers, but real-provider execution, acquired data, and prerequisite approvals remain open.
