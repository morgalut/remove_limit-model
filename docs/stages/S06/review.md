# Stage S06 / Round 1 — Independent Review

## 1. Existing evidence

Reviewed the S06 analysis and implementation reports, the S06 source under
`src/llm_optimizer/infrastructure/memory/` and `src/llm_optimizer/domain/resources.py`,
`tests/performance/test_s06_scheduler.py`, the S06 evidence files, AGENTS.md, and the S06
section of the V2.0 specification. The implementation was introduced by commit `01c7aeb`;
the review was performed against current HEAD `889d0488c8c8f37e73570cf214744f5c81e7b113`.
No source or test files were changed during review.

## 2. Requirements and assumptions

S06 requires resource contracts, admission without fixture overcommit, exclusive training
leases, stale-lease and worker teardown handling, isolated KV/prefix caching, and an honest
GPU validation status. Its gate additionally requires a memory report containing peak VRAM,
host RSS, TTFT, tokens/s, I/O, and cold/warm results. The host has no GPU; fixture results
cannot substitute for real inference measurements.

## 3. Technical review

The scheduler uses a transactional SQLite admission path and refuses unknown estimates.
Training exclusivity, TTL reclamation, OOM peak recording, prefix-key isolation, LRU bounds,
and process-group teardown are implemented and covered by the scoped tests. Core purity was
checked with a repository search for forbidden heavy-library imports under `src/llm_optimizer/`;
none were found.

The implementation is an accounting/contract layer, not device enforcement. It does not
contain `worker-packages/inference/`, a vLLM paged-KV runtime, mmap weight loading, or a real
GPU smoke path. `gpu_validation_status()` correctly reports blocked rather than validated.

## 4. Test and command results

Commands actually run from the repository root:

| Command | Exit | Result |
|---|---:|---|
| `python3 -m unittest tests.performance.test_s06_scheduler tests.unit.test_s07_evaluation_gate tests.integration.test_s08_candidates` | 0 | 131 tests, OK |
| `python3 -m unittest discover -s tests -t .` | 0 | 794 tests, OK |
| `rg -n "import (torch\\|transformers\\|numpy\\|pydantic)|from (torch\\|transformers\\|numpy\\|pydantic)" src/llm_optimizer` | 0 | no matches |
| `git rev-parse HEAD` | 0 | `889d0488c8f...` |

The scoped S06 evidence attributes S06-T01 through S06-T06 to 39 passing tests. The live
run confirms the S06 suite remains green, but no GPU or real inference metric was observed.

## 5. Findings

* **HIGH — gate blocker, hardware/integration:** no real GPU validation or inference worker
  exists in the declared S06 scope. Therefore peak VRAM, TTFT, tokens/s, and inference I/O
  are not measured. The existing explicit `blocked_no_device` status is honest, but the S06
  gate cannot PASS on fixture-only evidence.
* **MEDIUM — design limitation:** the scheduler records declared reservations but cannot enforce
  them against a worker that exceeds its lease. Production enforcement remains an open owner/
  infrastructure decision; no fixture test proves device-level containment.
* **LOW — evidence freshness:** the checked-in S06 `commands.json` identifies an older commit,
  while this review ran at `889d048`. The live commands above are the authoritative review
  evidence for the current revision.

No correctness defect was found in the exercised fixture paths, and no unrelated files were
modified.

## 6. Required follow-up

Provide an approved GPU/runtime profile and execute a real inference smoke with peak VRAM,
host RSS, TTFT, tokens/s, I/O, and cold/warm measurements; add or deliver the scoped inference
worker integration. Document the enforcement decision for declared resource reservations.

## 7. Gate decision

**BLOCKED.** S06-T01–S06-T06 pass in the scoped tests, but the stage gate’s real memory report
and GPU/inference validation are unavailable on this host. `evidence/S06/gate.json` records the
independent decision and does not claim a PASS.
