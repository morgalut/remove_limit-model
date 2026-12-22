# Stage S12 / Round 1 — Implementation

Stage: **S12 — SDK, CLI and operational UX**. Role: implementation (not review; no self-approval).

## 1. Existing evidence

- Base commit at the start of the round: `9ea28e8`. The head moved to `a3d4e1d` during the round
  because parallel sessions were committing other stages, and **those sweeps committed this stage's
  files without this stage asking them to**: `git log -- src/llm_optimizer/api/session.py` names
  `0270d67` ("S09-S14: delta manager, fusion, optimizer, benchmarks and release"). Verified at the
  end of the round: `git diff HEAD -- src/llm_optimizer/api src/llm_optimizer/cli
  tests/unit/test_s12_sdk_cli.py schemas/report.json examples docs/operator` is **empty**, so the
  committed content is byte-identical to the working tree reviewed here; nothing stale was captured.
  Still uncommitted: `docs/stages/S12/{analysis,implementation}.md` and `evidence/S12/`.
  A reviewer should record `a3d4e1d` (plus a commit of the two reports) as the reviewed revision in
  `evidence/S12/gate.json`.
- No `gate.json` exists for any stage, including S03, S04, S05, S10 and S11 — this stage's declared
  prerequisites. Delivered under ADR-009; the conflict is recorded, not worked around (finding F-8).
- Evidence produced by this stage: `evidence/S12/commands.json`, `evidence/S12/tests.json`,
  `evidence/S12/unittest-verbose.log`. **`evidence/S12/gate.json` is intentionally absent**, and a
  test asserts it is (`[S12-T11]`).
- `configs/requirements/traceability.json` was **not** modified. The acceptance ids are declared in
  `docs/stages/S12/test_ids.json` for `scripts/merge_traceability.py` to merge centrally.

## 2. Requirements and assumptions

Implements FR-05, NFR-02, NFR-03, NFR-05, R-03, R-08 and CLI-01 for the operator surface under
acceptance ids S12-T01 … S12-T11. The open owner decisions D-S12-1 … D-S12-5 from `analysis.md`
section 7 are unchanged; each has a conservative default that fails closed, except **D-S12-3**,
which is a genuine gap and is written up as finding F-6.

## 3. Technical analysis

Unchanged from `analysis.md`. Two decisions are load-bearing and are now covered by executable
tests rather than prose:

1. **The exit reason is the only source of the process status.** `Outcome.exit_code` is derived
   from `ExitReason`, the CLI returns exactly that, and `--json` prints the same number it exits
   with. Text and JSON therefore cannot disagree with the shell.
2. **Absent evidence is structurally visible.** `schemas/report.json` requires every mandatory
   section, and an absent one must carry a cause.

## 4. Proposed implementation

As planned in `analysis.md` section 4. No path outside the stage scope was changed. The stage's own
`evidence/S12/` files were added because AGENTS.md requires them of every stage; `gate.json` was not.

## 5. Actual results

### Change summary (working tree)

| Area | Files | Lines |
|---|---|---|
| SDK | `api/session.py` (953), `api/reporting.py` (293), `api/exit_reasons.py` (125), `api/results.py` (77), `api/__init__.py` (44) | 1 492 |
| CLI | `cli/main.py` (455; was 139) | +316 |
| Schema | `schemas/report.json` (296) | 296 |
| Examples | `cli_tour.py` (132), `sdk_smoke.py` (106), `plan_and_explain.py` (59) | 297 |
| Operator docs | `cli.md` (147), `exit-codes.md` (81), `reports.md` (80) | 308 |
| Tests | `tests/unit/test_s12_sdk_cli.py` (904) | 904 |

The CLI keeps every command it had (`version`, `doctor`, `catalog list`, `schema validate`,
`stage status`) with its previous output shape, and adds `plan`, `run`, `status`, `report`,
`promote`, `rollback` and `contract`. `doctor`'s existing JSON document is unchanged and extended
with `blocked`, `host` and `summary` keys, so `jq` pipelines against it keep working.

### Commands actually executed

Recorded with real exit codes and durations in `evidence/S12/commands.json`
(host: Linux 6.8.0-138-generic, CPython 3.12.3, 12 CPUs, **no GPU**, `network_mode: offline`).

| Command | Exit |
|---|---|
| `python3 -m unittest tests.unit.test_s12_sdk_cli` | 0 |
| `python3 -m unittest tests.unit.test_s00_bootstrap` | 0 |
| `python3 -m unittest tests.unit.test_s12_sdk_cli tests.unit.test_s00_bootstrap` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 — **793 tests, 44.5 s** |
| `python3 -I examples/sdk_smoke.py` | 0 |
| `python3 -I examples/cli_tour.py` | 0 |
| `python3 -I examples/plan_and_explain.py` | 0 |
| `python3 -I -c "import llm_optimizer.api, llm_optimizer.cli.main"` (clean interpreter, heavy-import check) | 0 |
| `llmopt version` / `contract` / `doctor` / `plan --goal improve_coding` / `run --goal improve_coding --dry-run` | 0 |
| `llmopt plan --goal improve_coding --require-runnable` | **5** (`license_blocked`) |
| `llmopt run --goal improve_coding --execute` | **5** (`license_blocked`) |
| `llmopt plan --goal improve` | **4** (`unsupported_objective`, ambiguous) |
| `llmopt plan --goal uncensor` | **13** (`policy_refused`) |
| `llmopt status` | **9** (`not_found`, no registry on this host) |
| `llmopt schema validate report docs/stages/S00/work_order.json` | **1** (correctly invalid) |

Every non-zero code above is the documented, intended outcome, not a defect.

### Tests passed / failed / skipped

**65 S12 tests: 64 passed, 0 failed, 1 skipped.** The 28 S00 bootstrap tests, which pin the CLI
contract this stage extends, were run in the same invocation and **all 28 pass**. The repository-wide
suite is green: **793 tests, exit 0**.

| ID | Status | Tests | Covers |
|---|---|---|---|
| S12-T01 | PASS | 6 | codes unique, never shell-reserved, `by_code` round-trip, only pinned `ReasonCode` values, `contract` publishes the same table, outcome status derived from the reason |
| S12-T02 | PASS | 6 | parser == `IMPLEMENTED_COMMANDS`, all seven spec commands present, every command's help renders and shows its examples, no stub and no traceback for 11 invocations, usage errors for unknown command/option |
| S12-T03 | PASS | 4 | all 24 documented examples executed, placeholders closed, every example filed under the command it invokes, `plan_and_explain.py` runs offline |
| S12-T04 | PASS | 4 | `sdk_smoke.py` end to end, in-process SDK walk, every SDK method returns an `Outcome`, CLI and SDK agree on the same request |
| S12-T05 | PASS | 14 | 12 exit reasons produced from real invocations, each with a message and a cause or remedy; one JSON object on stdout; refusals to stderr in text mode |
| S12-T06 | PASS | 5 | SIGTERM and SIGINT → `cancelled` with the group gone, timeout → `timeout` with the group gone, dry run starts nothing, signal handlers restored |
| S12-T07 | PASS | 6 | schema requires every section, absences name a cause, a full report carries real lineage + PASS decision + device memory + audit links, CLI output validates, a forged decision is refused, text matches JSON |
| S12-T08 | PASS | 7 | shipped policy cannot reach PASS, five distinct refusal causes, `can_promote` agrees with the command, a fully approved promotion succeeds and rollback undoes it without deleting anything, rollback refuses a never-active target, `promote` creates no approval |
| S12-T09 | PASS | 6 | 10 commands under the socket guard, no heavy import in a clean interpreter, no installer/fetch call in `api/`, doctor reports blocked work without fetching or failing, archive-only is never runnable |
| S12-T10 | PASS (1 skip) | 2 + 1 | declared ids are implemented and their requirements exist; the matrix comparison **skips** until the lead merges |
| S12-T11 | PASS | 4 | scope paths exist, the operator exit-code table matches the code exactly, the operator doc lists every implemented command, no gate file written |

The cancellation tests are not simulated. `[S12-T06]` starts the real CLI in its own session, waits
for the worker to hand over its process-group id through a handshake file, sends a real `SIGTERM`,
then asserts both the exit code and `group_is_gone(pgid)`. A control case (`--dry-run`) asserts that
no handshake file is ever created, which proves the teardown assertions are caused by a real child
and not by the fixture.

### Measured metrics vs targets

| Metric | Target | Measured |
|---|---|---|
| S12 suite runtime | fast enough for every commit | 65 tests in **7.2 s** |
| Repository-wide suite | green | **793 tests, exit 0, 44.5 s** |
| Advertised commands without an implementation | 0 | **0** (12 of 12 reachable, each with a documented exit code) |
| Documented help examples executed | all | **24 of 24**, 0 usage errors, 0 tracebacks |
| Exit reasons reachable from a real invocation | all 15 | **15 of 15** — 12 in `[S12-T05]` (`ok`, `usage`, `invalid_config`, `unsupported_objective`, `license_blocked`, `offline_missing_dep`, `not_found`, `nothing_runnable`, `failed`, `oom`, `integrity_error`, `policy_refused`), 2 in `[S12-T06]` (`cancelled`, `timeout`), 1 in `[S12-T08]` (`approval_required`) |
| Orphan processes after cancellation | 0 | **0** (`group_is_gone` true in 3 teardown tests) |
| Heavy/third-party imports in `api/` + `cli/` | 0 | **0** in a clean `python3 -I` interpreter |
| Report sections validated against `schemas/report.json` | all | all, in 3 tests including the CLI's own output |

Note on the exit-reason row: all 15 reasons are asserted, but two are produced through a narrowed
path rather than a natural one on this host — `offline_missing_dep` requires a *routable* method, so
`[S12-T05]` substitutes a route trace with one runnable entry to reach the branch, and
`nothing_runnable` requires a registry with no capability contract, so the test builds an empty
project root. Both are declared here rather than presented as end-to-end evidence (finding F-7).

No metric here is extrapolated; each is the assertion of a named test in
`evidence/S12/unittest-verbose.log`.

## 6. Review findings and fixes

Findings raised by this implementation, for the independent reviewer. These are **not**
self-approved. F-2, F-3 and F-4 are defects found in this stage's own code and fixed in this round;
their reproductions are given so the reviewer can confirm the fix rather than trust it.

**F-1 · MEDIUM · six exit reasons have no `ReasonCode`.**
`usage`, `invalid_config`, `approval_required`, `not_found`, `policy_refused` and
`nothing_runnable` report `reason_code: null`. `ReasonCode` describes *worker* failures and is
pinned by `schemas/worker_result.json:8` (an `enum` of exactly nine strings) and by the S07/S08
tests, so extending it is a coupled change across a shared domain file, a schema and another
stage's tests. S12 did not make it.
Impact: a tool that keys only on `reason_code` cannot distinguish those six; it must key on
`exit_code` or `exit_reason`, which are stable and documented.
Recommendation: owner decision **D-S12-1**. Either accept the null mapping permanently and say so
in the spec, or schedule the coupled change. `docs/operator/exit-codes.md` documents the current
behaviour either way.

**F-2 · MEDIUM · `api/reporting.py:gate_decision_from_dict` leaked a domain invariant as a
traceback — fixed.**
A gate-decision file with `promotion_allowed: true`, or `PASS` together with reject reasons, made
`GateDecision.__post_init__` raise `InvariantViolation`, which escaped through `report` and
`promote` as an unhandled traceback. That violates the stage's own rule that a refusal is never a
traceback, and it meant a *forged* decision produced a crash rather than a stated refusal.
Reproduction (before the fix): write `GateDecision(...).to_dict()` with `promotion_allowed` flipped
to `true` and run `llmopt promote --db <db> --candidate <id> --gate-decision <file>` →
`InvariantViolation: a gate decision never allows promotion by itself`.
Fix: `gate_decision_from_dict` now catches `InvariantViolation`, `ValueError` and `TypeError` and
raises `CliError(INVALID_CONFIG)` naming the violated invariant.
Verification: `[S12-T05] test_invalid_config_from_broken_json_and_a_forged_decision` and
`[S12-T07] test_a_gate_decision_cannot_be_laundered_through_a_report` both failed before the fix and
pass after it.

**F-3 · LOW · the SDK raised for some refusals and returned an `Outcome` for others — fixed.**
`plan(["uncensor"])` raised `CliError` while `plan(["improve_coding"])` returned an `Outcome`, so
the documented contract ("never raises for an operational outcome") was false and every SDK caller
needed a `try`. Found by `examples/sdk_smoke.py`, which crashed on its own `promote` step.
Fix: a `_command(name)` decorator on every public method converts `CliError` into
`Outcome.failure(name, exc)`. The internal helpers `objective()` and `route_trace()` still raise, by
design, so they compose.
Verification: `[S12-T04] test_every_sdk_command_returns_an_outcome_not_an_exception` calls all nine
public methods with inputs that refuse and asserts an `Outcome` every time.

**F-4 · LOW · the self-test worker wrote into the project tree — fixed.**
`llmopt run --execute --fake-worker` without `--out` wrote `var/fake-worker.json` under the project
root, and `var/` is not in `.gitignore`, so a self-test dirtied `git status`.
Fix: without `--out` the handshake goes to `tempfile.mkdtemp()`.
Residual, **out of this stage's scope paths**: `var/` is still not ignored, and it is the SDK's
default workspace (`var/registry.db`, `var/artifacts`). No CLI command creates it — every read-only
command checks for the database instead of opening one, which is asserted by
`[S12-T05] test_not_found_for_an_absent_registry_pointer_and_artifact` — but
`LocalOptimizer.register()` with default paths will. Recommendation: add `var/` to `.gitignore`.

**F-5 · MEDIUM · the capability and host profile id namespaces are not reconciled anywhere.**
`configs/capabilities/*.json` name logical worker profiles (`train-gpu-profile`,
`merge-cpu-profile`, `eval-profile`, `search-cpu-profile`, `teacher-profile`,
`behavior-research-profile`, `inference-gpu-profile`), while `configs/profiles/profiles.json` names
host profiles (`linux-x86_64-py312-cpu`, `linux-x86_64-py312-cuda`, …). Nothing maps one to the
other, so a router caller has to invent the `available_profiles` set. If the set is wrong in the
permissive direction, a capability is reported as routable on a host that cannot run it.
S12's handling: `api/session.py: LOGICAL_PROFILE_NEEDS_GPU` derives availability from the single
observable fact — whether an accelerator is present — so GPU profiles are unavailable on this host
and no untested support is claimed. Note this is *masked* today: the licence precedence in the
router means `license_blocked` is reported before `unavailable_profile`, so the mapping has no
visible effect on the shipped repository.
Recommendation: owner decision **D-S12-2**; the mapping belongs in `configs/profiles/profiles.json`
or in each capability contract, not in S12's code.

**F-6 · MEDIUM · approval identity binding was deferred to S12 and S12 did not implement it.**
Owner decision **D-10** records "identity binding deferred to S12". This stage ships `--actor` as a
free string and accepts an approval as unsigned JSON (`approval_id`, `decision_digest`,
`approver_id`, `approver_role`). `can_promote` still enforces the three structural rules — the
approval must be bound to that exact decision digest, the role must be `owner` or
`release_manager`, and the evaluator may never approve its own decision — so an approval cannot be
replayed against another decision or self-issued by the evaluator. But anyone who can write the
file can write any `approver_id`.
Impact: promotion is refused correctly in every structural case, and is **not** protected against a
forged approval file by a local writer.
Recommendation: this is a real unmet deferral and should be weighed by the reviewer before any PASS.
Owner decision **D-S12-3**: either bind approvals to a signing key / OS identity in a later stage, or
record that local file-write access is accepted as equivalent to approval authority.

**F-7 · LOW · two exit reasons are asserted through a narrowed path, not end to end.**
`offline_missing_dep` needs a routable method, which does not exist on this repository, so
`[S12-T05]` temporarily substitutes `LocalOptimizer.route_trace` with a trace that has one runnable
entry. `nothing_runnable` needs a project with no capability contracts, so the test builds an empty
root. Both branches are real product code; only the *route* to them is constructed. Declared here so
the reviewer does not read the metrics table as end-to-end coverage.

**F-8 · LOW · S12 is delivered against unmet prerequisites, two of which do not exist.**
The spec requires S03, S04, S05, S10 and S11. No `gate.json` exists for any of them, and S10's
fusion selection and S11's planner/optimizer are not available as this stage needs them: there is no
`application/planner.py` or `application/optimizer.py`, so `plan` routes *capabilities* (S04) rather
than consuming a multi-objective experiment plan, and `run` has no trial orchestration to drive.
ADR-009 authorises parallel delivery, so this is recorded, not worked around. A reviewer should
confirm with the owner that the narrower `plan`/`run` semantics are acceptable, and that S11 will
extend them rather than replace them.

**F-9 · LOW · the *allowed* promotion path is covered with a hand-built `GateDecision`.**
No evaluation gate on this repository can return PASS (owner decision D-07), so
`[S12-T08] test_a_fully_approved_promotion_succeeds_and_rollback_undoes_it` constructs a PASS
`GateDecision` value object directly. The registry compare-and-swap, the CAS re-verification, the
approval row and the rollback in that test are all real; only the decision is a fixture. The
refusal path — the one that is reachable today — is covered by five distinct causes with real inputs.

**F-10 · INFO · `scripts/stage_evidence.py` mis-attributes the status of any test whose method has
a docstring.** `unittest -v` prints `str(test)` and the docstring's first line on separate lines and
appends `... ok` / `... skipped` to the **second** one, so the script's
`line.rsplit("... ", 1)` finds no status on the matched line and silently defaults to `ok`. A
skipped or failing documented test would be recorded as passing. Reproduction: run the script for
any stage whose tests have method docstrings and compare the per-id skip counts with the log.
This stage's `evidence/S12/tests.json` was generated with a corrected parser that reads the status
from the following line and asserts that its own total equals the runner's. Out of this stage's scope
paths; recommended as a central fix so other stages' evidence is not quietly wrong.

**F-11 · INFO · one command beyond the spec's list, and one deliberate omission.**
`llmopt contract` was added because the gate asks for a "compatibility contract" and an operator
needs to read the exit-code table without the source. There is no `llmopt register`: importing
weights is S03's operation and the spec's S12 command list does not include it; the SDK exposes
`LocalOptimizer.register` and `docs/operator/cli.md` says so.

**F-12 · INFO · the traceability self-test skips until the lead merges.**
`configs/requirements/traceability.json` has no `s12_tests` block, and no stage agent may write it.
`[S12-T10] test_traceability_matrix_agrees_once_the_lead_has_merged` therefore **skips** with that
reason and asserts the invariant once `scripts/merge_traceability.py` has run. A skip was chosen
over `@unittest.expectedFailure` so that the merge makes the test assert, rather than turning it
into an unexpected success that fails the suite. One pre-existing mapping already references
`S12-T01` under FR-05; `docs/stages/S12/test_ids.json` is consistent with it.

## 7. Gate decision

**BLOCKED — pending independent review.** This stage may not pass its own gate (AGENTS.md rule 6),
and `evidence/S12/gate.json` is intentionally absent until a reviewer writes it.

Acceptance items for the gate as the spec words it — *"CLI examples and compatibility contract; no
advertised unimplemented command"*, with mandatory coverage *"local SDK smoke succeeds; errors
actionable; report has lineage, skipped reasons, eval and memory evidence"*:

- **No advertised unimplemented command** — met. 12 of 12 registered commands execute and end with a
  documented exit code; `[S12-T02]` asserts no traceback, no stub and no usage error across 11
  invocations, and that the parser and `IMPLEMENTED_COMMANDS` agree.
- **CLI examples** — met. All 24 examples printed in help are executed by `[S12-T03]` and by
  `examples/cli_tour.py`; they come from the same `EXAMPLES` map the epilogs are built from.
- **Compatibility contract** — met. `llmopt contract` publishes commands, the exit-code table and
  document versions; `[S12-T01]` asserts the published table equals the code's, and `[S12-T11]`
  asserts `docs/operator/exit-codes.md` documents exactly the shipped codes.
- **Local SDK smoke succeeds** — met. `examples/sdk_smoke.py` exits 0 offline, including the two
  refusals it requires (`approval_required`, `not_found`).
- **Errors actionable** — met. The suite reaches all 15 exit reasons from real invocations and
  asserts a message plus a cause or remedy for every refusal; two are reached through a narrowed
  path (finding F-7).
- **Report has lineage, skipped reasons, eval and memory evidence** — met, with the honest caveat
  that on this host the evaluation and device-memory evidence is a fixture supplied to the command,
  because no benchmark dataset (D-08) and no accelerator (D-02) exist. The *mechanism* is tested
  against real inputs; the *content* on this host is marked `absent` with its cause.

Unmet or unresolved for the reviewer to weigh:

- **F-6** — approval identity binding was deferred to S12 by owner decision D-10 and is not
  implemented. This is the most significant gap in the stage.
- **F-8** — prerequisites S10 and S11 do not exist, so `plan` and `run` have narrower semantics than
  the spec's "multi-objective experiment" framing implies.
- **F-1, F-5** — open owner decisions D-S12-1 and D-S12-2.
- The stage's code was committed by a parallel session's sweep commit rather than as a scoped S12
  commit (see section 1). The content is verified identical to the reviewed working tree, but the
  spec's "one scoped branch / commit series" protocol was not followed for it, and the two stage
  reports are still uncommitted.
- `configs/requirements/traceability.json` has not been merged, so the stage's ids are declared but
  not yet in the shared matrix (F-12).
