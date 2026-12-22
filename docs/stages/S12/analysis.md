# Stage S12 / Round 1 — Analysis

Stage: **S12 — SDK, CLI and operational UX**. Role: analysis (no self-approval of any gate).
Objective per spec: *expose a consistent local user experience and explain decisions.*

## 1. Existing evidence

- Base commit at the start of this round: `9ea28e8` ("S08: candidate generation that cannot
  overwrite its base"); the repository moved to `a3d4e1d` while this stage was being written, by
  parallel sessions working on other stages, one of which also swept this stage's files into
  `0270d67`. See `implementation.md` section 1 for the verified commit state.
- **No `evidence/SXX/gate.json` exists for any stage**, including this stage's declared
  prerequisites. Delivered under ADR-009 (parallel delivery), recorded here as a conflict with the
  spec's prerequisite rule rather than worked around.
- Prerequisites per spec: S03, S04, S05, S10, S11.
  - S03 (CAS, registry, promotion/restore) — present and used directly.
  - S04 (capability registry, router) — present and used directly.
  - S05 (semantic keys, DAG, cache) — present; not needed by the S12 surface.
  - **S10 and S11 are not available as this stage needs them.** There is no
    `application/planner.py` or `application/optimizer.py`, so there is no multi-objective
    experiment plan for `run` to execute and no fusion selection for `report` to summarise.
- Evidence this stage produced: `evidence/S12/commands.json`, `evidence/S12/tests.json`,
  `evidence/S12/unittest-verbose.log`. **`evidence/S12/gate.json` is intentionally absent.**

## 2. Requirements and assumptions

Implements FR-05, NFR-02, NFR-03, NFR-05, R-03, R-08 and CLI-01 for the operator surface, under
acceptance ids S12-T01 … S12-T11 (`docs/stages/S12/test_ids.json`).

Mandatory coverage the gate names: *local SDK smoke succeeds; errors actionable; report has
lineage, skipped reasons, eval and memory evidence.* Gate acceptance: *CLI examples and
compatibility contract; no advertised unimplemented command.*

Explicitly out of scope and excluded:

- any network access, download, clone, `pip install` or automatic acquisition (AGENTS.md rule 2);
- executing any vendored or archive-only source (rule 4, rule 7);
- creating an approval, lowering a threshold or self-approving a gate (rule 6);
- a `register`/import command (that is S03's operation, and the spec's S12 command list does not
  include it) — the SDK exposes `LocalOptimizer.register` for scripts and examples.

Unknowns requiring an owner decision are listed in section 7.

## 3. Technical analysis

### Reuse, not reimplementation

| Need | Existing contract reused |
|---|---|
| objective parsing, refusal of safeguard removal | `domain.objective.parse_goal`, `ObjectiveSpec` |
| explaining every method's outcome | `application.route.route` → `RouteTrace` (S04) |
| promotion rule | `domain.gate.can_promote`, `domain.registry.check_promotion`, `application.promote` |
| rollback | `application.restore.RestoreVersion` (S03) |
| artifact import and lineage | `application.register_artifact`, `SqliteRegistry.lineage` |
| byte-level re-verification | `ContentAddressedStore.verify` |
| audit links | `SqliteRegistry.audit_events`, `verify_audit_chain` |
| memory/resource evidence | `ResourceScheduler.usage_report`, `build.profile.host_report` |
| worker supervision and group teardown | `infrastructure.memory.supervisor.supervise` (S06) |
| schema validation | `infrastructure.schema_validation` |
| offline tripwire | `infrastructure.security.offline.network_disabled` |

Nothing in that list is re-implemented. The only genuinely new logic is the exit-reason contract,
the outcome envelope, the report assembly and the CLI/SDK surface itself.

### Structured exit reasons

The spec asks for "structured exit reasons". The design constraint is that an operator must be able
to tell *why* something stopped **from the exit code alone**, and that the mapping stays stable
across versions. Three options were considered.

1. Reuse `domain.errors.ReasonCode` directly as the exit code set. Rejected: the taxonomy has nine
   values and describes *worker* failures only. A usage error, an unreadable config, a missing
   approval or an empty plan have no member, and the most important operational outcome of this
   repository — "promotion is refused because no approval is bound to a PASS decision" — would be
   unrepresentable.
2. Extend `ReasonCode`. Rejected: `ReasonCode` is pinned by `schemas/worker_result.json` (an `enum`
   of exactly those nine strings) and by the S07/S08 tests; extending it is a coupled change to a
   shared file, a schema and other stages' tests, which AGENTS.md's "additively and only when
   required" rule does not cover. Recorded as finding F-1 and open decision D-S12-1.
3. **Chosen:** a separate, closed `ExitReason` enum in `api/exit_reasons.py`. Each member carries a
   stable integer code, the matching `ReasonCode` where one exists, a one-line summary and a
   `retryable` flag derived from the domain's own `TRANSIENT_REASONS`. Six members report
   `reason_code: null` and the documentation says exactly why.

### Report rendering

The failure mode to design against is a report that *looks* complete because a section with no
evidence was simply omitted. The countermeasure is structural: `schemas/report.json` marks
`lineage`, `skipped`, `evaluation`, `resources` and `audit` as `required`, and each is a
`{"status": "present"|"absent", "reason": …}` block. A section with no evidence must therefore
appear with `status: "absent"` and a non-empty cause. The schema also pins
`promotion_allowed: false` and `approval_required: true` inside every rendered gate decision, so a
report cannot carry a decision that claims to promote on its own.

### Cancellation

`supervise()` already starts a worker with `start_new_session=True` and tears down the whole process
group in a `finally` block. The only thing missing for `Ctrl-C` / SIGTERM is a handler that raises
inside `communicate()`; the existing `finally` then kills the group on the way out. No new teardown
code is written, and the test asserts the group is gone with `group_is_gone(pgid)` rather than
assuming it.

### Risks and failure cases planned for

| Risk | Handling | Test |
|---|---|---|
| a command is advertised but cannot work | every command answers with a structured reason; none is a stub | S12-T02 |
| help drifts from the implementation | examples live in one `EXAMPLES` map used by both the epilogs and the test, and each is executed | S12-T03 |
| a refusal surfaces as a traceback | every public SDK method returns an `Outcome`; the CLI asserts no traceback for any command | S12-T02, S12-T04 |
| a forged gate decision is rendered or promoted against | the domain invariants re-run on load; violations become `invalid_config` | S12-T05, S12-T07 |
| a cancelled run leaves a worker holding memory | process-group teardown, asserted with `group_is_gone` | S12-T06 |
| an absent measurement reads as a pass | schema-required sections with an explicit cause | S12-T07 |
| the CLI quietly creates state in the repo | read-only commands never create a database or store; the self-test worker writes to a temp dir | S12-T06 |

## 4. Proposed implementation

Scope paths only: `src/llm_optimizer/api/` (new), `src/llm_optimizer/cli/main.py` (extended),
`schemas/report.json` (new), `examples/*.py` (new), `docs/operator/*.md` (new),
`tests/unit/test_s12_sdk_cli.py` (new), `docs/stages/S12/`. Plus this stage's own
`evidence/S12/{commands,tests}.json` and the raw log, which AGENTS.md requires of every stage.
`configs/requirements/traceability.json` is **not** touched; the ids are declared in
`docs/stages/S12/test_ids.json` for the lead to merge.

| File | Purpose |
|---|---|
| `api/exit_reasons.py` | the closed `ExitReason` set, the `ReasonCode` mapping, `CliError` |
| `api/results.py` | `Outcome`: one value for success and failure, JSON and text renderings |
| `api/reporting.py` | report sections, gate-decision round-trip, schema validation, text view |
| `api/session.py` | `LocalOptimizer`: doctor, plan, run, status, report, promote, rollback, register |
| `cli/main.py` | argparse front end; the seven spec commands plus `contract`, as thin renderers |
| `schemas/report.json` | the report contract, with the mandatory sections `required` |
| `examples/` | `sdk_smoke.py`, `plan_and_explain.py`, `cli_tour.py` — all offline, all executed by tests |
| `docs/operator/` | `cli.md`, `exit-codes.md`, `reports.md` |

Planned commands, with the exit reason an operator should expect on this repository today:

| command | state today |
|---|---|
| `doctor` | fully functional; reports 7 blocked items with causes and remedies, exit 0 |
| `plan` | fully functional; routes and explains, exit 0 (or the dominant blocker with `--require-runnable`) |
| `run --dry-run` | fully functional; starts nothing |
| `run --execute --fake-worker` | fully functional; real supervision, timeout, cancellation, teardown |
| `run --execute` (real worker) | structurally blocked: exits `license_blocked` (5) or `offline_missing_dep` (6) |
| `status` | fully functional against a registry; `not_found` (9) when none exists |
| `report` | fully functional; absent evidence is named, not hidden |
| `promote` | fully functional **and refusable**: `approval_required` (7) on this repository, by design |
| `rollback` | fully functional against a registry with pointer history |
| `contract`, `version`, `catalog list`, `schema validate`, `stage status` | fully functional |

Commands planned and the exact invocations to be executed are recorded, with their real exit codes,
in `evidence/S12/commands.json`.

## 5. Actual results

See `docs/stages/S12/implementation.md` section 5.

## 6. Review findings and fixes

See `docs/stages/S12/implementation.md` section 6.

## 7. Gate decision

**BLOCKED — pending independent review.** This stage may not pass its own gate (AGENTS.md rule 6).

### Open decisions for the owner

| ID | Question | Default in force |
|---|---|---|
| **D-S12-1** | Should `domain.errors.ReasonCode` grow members for operator-level stop reasons (usage, invalid config, approval required, not found, policy refusal, empty plan)? It is a coupled change to `schemas/worker_result.json` and the S07/S08 tests. | Those six exit reasons report `reason_code: null`, documented in `docs/operator/exit-codes.md`. |
| **D-S12-2** | How do the *logical* worker profile ids in `configs/capabilities/*.json` (`train-gpu-profile`, `merge-cpu-profile`, …) map to the *host* profile ids in `configs/profiles/profiles.json` (`linux-x86_64-py312-cpu`, …)? Nothing in the spec reconciles the two namespaces. | `api/session.py: LOGICAL_PROFILE_NEEDS_GPU` derives availability from the one observable fact — whether an accelerator is present. CPU profiles are available, GPU profiles are not. |
| **D-S12-3** | Who may sign an approval, and how is that identity bound? Owner decision **D-10** deferred approval identity binding to S12. **S12 did not implement it**: `--actor` is a free string and an approval record is unsigned JSON. | `can_promote` still enforces role, digest binding and non-self-approval, so an approval cannot be *reused* or *self-issued*; it can be *forged* by anyone with write access to the file. See finding F-6. |
| **D-S12-4** | Is `run --execute --fake-worker` acceptable as a shipped flag, or should the self-test worker be test-only? | Shipped, documented as a self-test, and the outcome states that no model artifact was produced. |
| **D-S12-5** | Should `llmopt register` exist, so an operator can import an original without writing Python? | Not shipped; `LocalOptimizer.register` covers it for scripts and examples. |
