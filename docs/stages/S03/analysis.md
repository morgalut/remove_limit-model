# Stage S03 / Round 1 — Analysis

Stage: **S03 — DDD core, immutable CAS and registry**. Prerequisites per spec: S00, S02.
Scope paths: `src/llm_optimizer/domain/`, `ports/`, `infrastructure/persistence/`, `migrations/`, `tests/unit/`.

## 1. Existing evidence
- Base commit `147aedb` ("S00: bootstrap core skeleton, schemas, policies, catalog, ADRs, AGENTS.md").
  S03 work sits in the working tree on top of that commit and is **not yet committed**.
- Prior gates: `evidence/S00/gate.json` does **not exist** — S00 has an analysis report and a passing
  test log only. Under the spec's strict sequence S03 may not start before S00 and S02 pass their gates.
  ADR-009 (accepted on the owner's instruction) relaxes the sequence so independent stages are built in
  parallel; the unmet prerequisite is recorded here and in section 7 rather than treated as satisfied.
- **S02 is a genuine prerequisite gap, not just an ungated one**: S02 (offline build, runtime profiles,
  license boundary) is itself only partially implemented. S03 does not depend on S02 at runtime — the
  persistence layer is stdlib-only — so the ordering conflict is a reporting matter, not a code defect.
- Spec revision 2.0, `sha256:cf782ec57fe1cc49e7dbdf7325b3ee4f3b15bb4c04a60c6c9609a567c2e8692b`.
- Host observed 2026-12-22: Linux 6.8.0-138-generic x86_64, CPython 3.12.3, SQLite 3.45.1, no NVIDIA GPU.

## 2. Requirements and assumptions
Objective: a deterministic domain, verifiable artifact lineage and transactional persistence that cannot
point at an incomplete artifact.

| Requirement | Why it lands in S03 |
|---|---|
| FR-05 | Version management, compare against the original, rollback, evidence reports |
| NFR-01 | Core imports no Torch/Transformers/vendored package (ADR-001, ADR-008) |
| NFR-03 | Fail-closed; promotion is manual and needs approval + gate evidence |
| NFR-05 | Machine-readable contracts validate |
| R-04 | Weight integrity: original SHA-256, lineage, reconstruction |
| R-08 | Recovery: clean restore after a crash, no silent data loss |

Acceptance test IDs declared for this stage: **S03-T01 … S03-T07** (`configs/requirements/traceability.json`,
key `s03_tests`).

Explicitly out of scope: model weights themselves, GPU work, network access, license decisions,
capability routing (S04), the compute DAG and cache (S05).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-10 | Who may sign an `Approval`? The registry enforces *that* one exists, not *who* may issue it. | Any actor string; identity binding deferred to S12. |
| D-11 | Retention for quarantined objects — they are never deleted and consume disk. | Keep forever; operator prunes manually. |
| D-12 | Outbox retention after delivery (rows are retained by trigger). | Keep forever in V1; revisit in S14. |
| D-13 | `allow_pickle` is an explicit opt-in. Should any production profile ever enable it? | Default off everywhere; no shipped config enables it. |

## 3. Technical analysis

### Contracts reused rather than re-implemented
- `domain/canonical.py` — `canonical_json`, `digest_of`, `is_digest`. Every identity in this stage is a
  canonical-JSON SHA-256 digest; `hash()` is never used for persistent identity.
- `domain/artifacts.py` — `ArtifactRef`, `ArtifactKind`, `ReasonCode`, `GateStatus` from S00.
- `domain/errors.py` — `InvariantViolation`, `PolicyViolation`, `DomainError`; only OOM/TIMEOUT retry.
- `ports/artifact.py`, `ports/registry_store.py` — the Protocols the adapters satisfy, so application
  services depend on interfaces and never on SQLite or the filesystem directly.

### Dependency direction
`application/` → `ports/` → `domain/`; `infrastructure/persistence/` implements `ports/` and is injected.
Nothing in `domain/` imports from `infrastructure/`. Verified statically by [S00-T04] and [S03-T01].

### Crash windows between the filesystem and SQLite
Publishing an artifact touches two systems that cannot share one transaction. The ordering is therefore
chosen so that every interruption leaves a *recoverable* state, never a *wrong* one:

1. stage into `tmp/` → fsync files → fsync directories bottom-up → make read-only
2. **atomic publish**: `rename(staging, cas/<aa>/<hex>)` → fsync parents
3. insert the registry row (with its audit + outbox rows) in one `BEGIN IMMEDIATE` transaction

| Crash point | State on disk | Recovery |
|---|---|---|
| during staging | orphan dir in `tmp/`, nothing in `cas/` | `cleanup_tmp` removes it; retry re-imports |
| after publish, before insert | complete, verifiable CAS object, no DB row | reported as `unregistered_cas`; a retry adopts it idempotently; **never auto-deleted** |
| inside the transaction | WAL rolls back | no row, no audit event, DB still consistent |
| after commit, before outbox drain | row committed, outbox pending | at-least-once drain; sink deduplicates by `outbox_id` |

The reverse order (DB row first) is rejected: it would allow the registry to reference bytes that do not
exist, which is precisely the "pointer to an incomplete artifact" the gate forbids.

### Risks and failure cases
- **Silent corruption** of published bytes (bit rot, external edit). Mitigated by re-hashing on `verify`,
  quarantine-not-delete, and re-verification before every promotion.
- **Lost update on the active pointer** under concurrency. Mitigated by `expected_generation`
  compare-and-swap inside `BEGIN IMMEDIATE`, plus a trigger that enforces monotonic generations.
- **Path traversal / symlink escape** on import, which could copy host secrets into the CAS.
  Mitigated by `validate_relpath` and realpath containment checks before any byte is read.
- **Code-executing formats**: `.pkl/.pt/.ckpt/.joblib` are refused by default, and `.bin` files are
  sniffed for pickle streams, so an "artifact" cannot smuggle executable payloads (spec 05).
- **Audit forgery**: append-only triggers plus a hash chain, so tampering is detectable even if the
  triggers are dropped by someone with direct database access.
- Licence/safety: this stage stores bytes and never interprets them; no archive-only repository is
  imported, built or executed here.

### Budget
CPU-only, no GPU. Tests use kilobyte fixtures in `TemporaryDirectory`; the whole S03 suite runs in a few
seconds and needs well under 100 MB of disk.

## 4. Proposed implementation
Files: `domain/{model_artifact,registry,experiments}.py`, `ports/{artifact,registry_store,audit}.py`,
`infrastructure/persistence/{cas,sqlite,migrations,events,reconcile}.py`,
`application/{register_artifact,promote,restore}.py`, `migrations/0001_initial.sql`,
tests in `tests/unit/`, `tests/concurrency/`, `tests/recovery/`.

Planned commands (all offline, none destructive):
`python3 -m unittest discover -s tests -t .` and the three per-suite runs recorded in
`evidence/S03/commands.json`. No network, no `pip install`, no vendored code executed.

Rollback: the stage adds new modules and one migration; reverting the working tree to `147aedb` removes
them. Migrations are numbered and checksum-pinned, so a modified applied migration is refused rather than
silently re-applied.

## 7. Gate decision
**Analysis complete.** Implementation proceeded under the owner's parallel-delivery instruction (ADR-009).
Results are in `implementation.md`; the gate stays un-passed pending independent review, and
`evidence/S03/gate.json` is deliberately absent — only a reviewer writes it.
