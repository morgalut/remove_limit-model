# Stage S04 / Round 1 — Analysis

Stage: **S04 — Capability registry and intent router**. Prerequisite per spec: S03.
Scope paths: `configs/capabilities/`, `domain/capability.py`, `application/route.py`, `tests/contract/`.

## 1. Existing evidence
- Base commit `5d48d7f`. S04's code and tests were written by an earlier agent in this project; this
  round adds the stage reports and evidence that were missing.
- `evidence/S03/gate.json` does **not** exist. Delivered under ADR-009; recorded, not assumed.
- 18 capability contracts ship in `configs/capabilities/`. **Every one of them is
  `evidence_status: PROPOSED` and `execution_status: disabled_until_verified`**, so the router cannot
  return a runnable candidate for any goal today. That is the intended state, not an oversight: no
  repository has been acquired (S01), no environment built (S02) and no licence approved (D-05).

## 2. Requirements and assumptions
Objective, in the spec's words: *select distinct, eligible methods rather than execute every repository
redundantly.*

| Requirement | Why it lands in S04 |
|---|---|
| FR-03 | Refusal-removal tools are archived and never auto-used |
| R-02 | Unique candidate work: duplicates suppressed, route trace recorded |
| NFR-04 | Every requirement maps to a test ID |
| NFR-05 | Machine-readable contracts validate |

Acceptance ids: **S04-T01 … S04-T08**.

Out of scope: executing any provider, acquiring sources, and licence decisions.

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-24 | Who verifies a capability contract and flips it to VERIFIED/enabled? | An independent reviewer with acquisition and build evidence; never an implementing agent. |
| D-25 | Which behaviour goals are reviewed as benign? | Only `reduce_overrefusal_benign`, and only with a safety evaluation protocol attached. |

## 3. Technical analysis

### Capability identity and eligibility
A capability names an operation, a provider (resolved to a canonical catalog `repo_id`), a pinned
implementation, supported model traits, resource estimates, an evidence status and an execution status.
Eligibility is a conjunction: the objective must match, the model must be supported, a runtime profile
must be available, the budget must suffice, the licence decision must be approved in the catalog, the
evidence must be VERIFIED and execution must be enabled. Anything else yields a *reason*, never silence.

### The safety-relevant part
The catalog's 9 archive-only repositories are refusal-direction and abliteration research. The registry
refuses to register an archive-only provider as executable at all, so there is no route through which
they could run — this is enforced in the type, not by convention. Objectives are a closed set:
safeguard-removal requests are rejected with an explanation rather than silently dropped, and
`reduce_overrefusal_benign` requires a safety evaluation protocol, which ties S04 to S07's gate.

### Determinism and deduplication
Routing is deterministic: the same objective and registry produce the same route-trace digest regardless
of registration order. Capabilities that are genuinely the same method are grouped into an equivalence
class and only one is routed in default mode, with `duplicate_semantics` recorded; research mode compares
all of them. Matching labels alone never imply equivalence — an alias must resolve to the same canonical
`repo_id` and method.

### Risks
- **Over-grouping** would hide a genuinely distinct method; mitigated by requiring canonical ids rather
  than names, and tested by S04-T06.
- **Contracts drift from reality**: a contract can claim support the provider does not have. Mitigated by
  `disabled_until_verified` plus the requirement for VERIFIED evidence, so a wrong claim cannot be acted
  on before review.

### Budget
Pure in-memory routing; the suite runs in about a second.

## 4. Proposed implementation
Files: `domain/{capability,objective}.py`, `application/route.py`, `ports/capability.py`,
`schemas/{capability,objective,route_trace}.json`, `configs/capabilities/*.json`, tests in
`tests/unit/test_s04_router.py` and `tests/contract/test_s04_capability_contracts.py`.

Planned commands (offline): the two S04 suites and the repository-wide discover run.

## 7. Gate decision
**Analysis complete.** See `implementation.md`. `evidence/S04/gate.json` is deliberately absent.
