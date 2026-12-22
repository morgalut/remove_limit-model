# Stage S04 / Round 1 — Implementation

Stage: **S04 — Capability registry and intent router**. Role: implementation.

## 1. Existing evidence
- Base commit `5d48d7f`; this round's change (reports and evidence) is in the working tree.
- No `evidence/S03/gate.json`. Delivered under ADR-009.
- Evidence: `evidence/S04/commands.json`, `evidence/S04/tests.json`,
  `evidence/S04/unittest-verbose.log`.

## 2. Requirements and assumptions
Implements FR-03, R-02, NFR-04 and NFR-05 for the registry and router, under acceptance ids
S04-T01 … S04-T08. Owner decisions D-24 and D-25 remain open.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing properties are: archive-only providers cannot be
registered as executable; objectives are a closed, reviewed set; routing is deterministic and
order-independent; and every eligible, blocked or skipped capability carries a reason.

## 4. Proposed implementation
The code and tests were already present. This round added `docs/stages/S04/{analysis,implementation}.md`
and `evidence/S04/*`, which the stage was missing, and verified the suites against the spec's mandatory
coverage. No source file was changed.

## 5. Actual results

### Change summary

| Area | Files | Lines |
|---|---|---|
| Domain | `capability.py` (331), `objective.py` (248) | 579 |
| Application | `route.py` | 358 |
| Port | `capability.py` | 39 |
| Schemas | `capability.json` (133), `objective.json` (34), `route_trace.json` (76) | 243 |
| Config | `configs/capabilities/*.json` | 18 contracts |
| Tests | `test_s04_router.py` (450), `test_s04_capability_contracts.py` (179) | 629 |

### Commands actually executed
From `evidence/S04/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, `network_mode: offline`):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.unit.test_s04_router` | 0 |
| `python3 -m unittest tests.contract.test_s04_capability_contracts` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 (was 1 before F-1 was resolved; see section 6) |

### Tests passed / failed / skipped
**51 tests, 51 passed, 0 failed, 0 skipped**, each attributed to a declared acceptance id.

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S04-T01 | PASS | 7 | **deterministic routing on fixed config**; **duplicate candidates suppressed** |
| S04-T02 | PASS | 10 | archive-only providers never registered or routed; benign goals only |
| S04-T03 | PASS | 8 | shipped contracts validate, reference catalog providers, all PROPOSED + disabled |
| S04-T04 | PASS | 7 | objectives immutable; ambiguous and safeguard-removal requests rejected |
| S04-T05 | PASS | 9 | **every eligible/blocked/skipped method explained** |
| S04-T06 | PASS | 6 | alias resolution; one library serving several zones; labels never imply equivalence |
| S04-T07 | PASS | 3 | zero runnable candidates for every goal and mode, each explained; traces validate |
| S04-T08 | PASS | 1 | traceability |

### Measured metrics vs targets
| Metric | Target | Measured |
|---|---|---|
| Shipped capability contracts | all PROPOSED + disabled_until_verified | **18 of 18** |
| Runnable candidates with the shipped config | 0, each explained | **0**, all explained |
| Route-trace digest stability across registration orders | identical | **identical** |
| Archive-only providers registrable as executable | 0 | **0** |

## 6. Review findings and fixes
**F-20 · INFO · S04's own deliverables were missing, not its code.** The stage had working code and tests
but no `analysis.md`, no `implementation.md` and no evidence files, because its agent was interrupted
immediately after writing the contract tests. That gap is closed here. The interruption is also why
`configs/requirements/traceability.json` and `schemas/capability.json` showed as modified in the working
tree at the start of this session with no accompanying report.

**F-21 · LOW · the router is correct but currently inert.** With every contract disabled, S04-T07
asserts zero runnable candidates. That is the right fail-closed default, but it means the router's
*eligibility* logic is exercised only against fixtures, not against a real provider. A reviewer should
re-run S04 after the first capability is verified (D-24).

**F-1 (from S03) is RESOLVED.** The preserved-source tree was relocated from `src/llm_optimizer/vendor/` to `vendor/` at the repository root on 2026-12-22 with the owner's approval, after the parallel clone stopped. `llm_optimizer.vendor` is no longer importable and the repository-wide suite is green (352 tests, exit 0).

## 7. Gate decision
**BLOCKED — pending independent review.** `evidence/S04/gate.json` is intentionally absent.

Against this stage's gate ("Capability inventory and route evidence; no claim of untested model support")
and its mandatory coverage:
- All three mandatory items pass, and route traces validate against `schemas/route_trace.json`.
- No model support is claimed: every contract is PROPOSED and execution-disabled, and the router returns
  zero runnable candidates with reasons.
- Not satisfied: the change is uncommitted, S03's gate does not exist, and the repository-wide suite is
  red from F-1.
