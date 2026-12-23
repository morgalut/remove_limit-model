# `llmopt` — operator guide

The options interface can be installed locally and run from this checkout:

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/llmopt-options --root . --interactive
.venv/bin/llmopt-options --root . --config examples/options.json --action dry-run --json
```

`llmopt-options` accepts the same JSON options from a terminal, script, or another UI.
Its `--json` output contains a stable outcome shape, including the exit code and reasons.
The first menu choice, **Start a guided run**, walks through goal selection and checks
whether a method can run. In **Goals**, use Space or Enter to check several goals, then
choose **Apply selected goals**. When a method is ready, the guide asks before starting.
If nothing can run, it shows the blocker and next step. **More options** contains the
candidate limit, mode, datasets, safety protocol, plan preview, dry run, and direct Run.
Escape returns from a detail screen; `q` exits. Each screen replaces the previous one,
so results do not pile up in the terminal. The menu requires a real terminal.
The JSON actions are `doctor`, `plan`, and `dry-run`; this installation has no approved
model worker, so these actions explain current capabilities without claiming a model run.
For the default coding plan's exact provider review list, see [provider-review.md](provider-review.md).

Everything here runs **offline**. No command fetches, clones, installs or executes vendored code;
online acquisition lives in `scripts/preserve/` and happens only with recorded owner approval
(AGENTS.md rule 2). Nothing here removes model safeguards: that request is refused by name, with an
explanation, and the tools that do it are preserved as source and never executed.

```sh
python3 -m llm_optimizer.cli.main --help     # from a checkout, with src/ on PYTHONPATH
llmopt --help                                # once installed (pyproject [project.scripts])
```

Two global options come before or after the subcommand:

| option | meaning |
|---|---|
| `--root PATH` | project root holding `configs/`, `schemas/`, `manifests/` (default: `.`) |
| `--json` | print exactly one machine-readable `cli_outcome` object on stdout |

Exit codes are a documented contract — see [exit-codes.md](exit-codes.md) or run
`llmopt contract`.

## Commands

Every command below is implemented; the CLI advertises nothing it cannot do (`[S12-T02]`). Each
one's `--help` ends with worked examples that are executed by the test suite (`[S12-T03]`), so the
help can never describe an interface that does not exist.

### Read-only

| command | what it does |
|---|---|
| `llmopt version` | SDK and specification revision |
| `llmopt contract` | the compatibility contract: commands, exit-code table, document versions |
| `llmopt doctor` | local invariant checks **plus** what is blocked on this host and why |
| `llmopt catalog list` | the preserved repository catalog, with track and licence decision |
| `llmopt schema validate` | validate a JSON document against a schema in `schemas/` |
| `llmopt stage status` | the reviewed gate status of one delivery stage |
| `llmopt plan` | route an objective and explain every method's outcome; starts nothing |
| `llmopt integrate` | resolve every method to its vendor worker and interpreter, and show the shared work a co-execution would reuse; starts nothing |
| `llmopt status` | active pointer, artifact count and audit-chain health |
| `llmopt report` | lineage, skipped reasons, evaluation and resource evidence, schema-validated |

### State-changing

| command | what it does |
|---|---|
| `llmopt run` | dry-run a plan (default) or execute it under a supervised, cancellable worker |
| `llmopt promote` | move the active pointer to a candidate — refuses without a PASS gate and a bound approval |
| `llmopt rollback` | move the active pointer back to a previously active, re-verified artifact |

`run`, `promote` and `rollback` all accept `--dry-run`, which checks every precondition and changes
nothing.

## `integrate`: what drives each method, and where it may run

`plan` answers *which* methods should run. `integrate` adds the two answers a plan needs before any
of them can actually reach vendor code:

* **what drives it** — the worker package bound to the capability
  (`infrastructure/adapters/dispatch.py`). A capability with no worker is a refusal with a reason,
  never a silent no-op: `no_worker_package`, `implementation_not_driven` (a worker exists for the
  zone but not that engine), or `superseded_by_core_search` (Optuna only — core implements the
  deterministic bounded search the specification permits instead).
* **where it may run** — the interpreter allowed to host it, from
  `manifests/runtime/environments.json`. Resolution is *deny by default*: an interpreter is eligible
  only because a reviewed manifest entry names it. There is no discovery pass over `environments/`,
  and no fallback to the core interpreter — core can never hold torch (rule 1), so a fallback would
  be a bug rather than a convenience.

It also reports the **shared work**. Capability contracts declare `shared_operation_ids`
(`load_model_weights`, `baseline_eval`, `tokenize`, `dataset_prep`); a co-execution runs each once
and feeds every consumer, instead of once per method. For five merge methods over one base model
that is two operations instead of ten, and the plan states the saving so it can be checked:

```sh
llmopt integrate --goal merge_compatible --json | jq '.data.plan.summary'
llmopt integrate --goal merge_compatible --json | jq -r '.data.resolutions[] | "\(.capability_id): \(.reason) \(.environment_id // "")"'
```

Archive-only repositories never appear. They are refused twice over — by identity and by interpreter
location — so a legitimate capability cannot borrow an interpreter that was built from archive-only
source. `llmopt integrate` starts nothing, exactly like `plan`.

The manifest is written by `scripts/probe_environments.py`, which inspects each interpreter with
`importlib.util.find_spec` and `importlib.metadata.version` — locating modules and reading
`dist-info`, never importing vendor code — and which skips every archive-only repository before any
subprocess starts.

## `doctor`: checks versus blocked work

`doctor` reports two different things and they must not be confused.

* **Checks** are invariants that must hold on any host (Python version, the config and schema
  directories exist, the catalog loads, archive-only repositories are not executable, no heavy
  library leaked into the core process). A failing check makes `doctor` exit `failed` (1).
* **Blocked items** are work this installation cannot do today: no accelerator, an empty
  wheelhouse, repositories with no approved licence decision, capabilities not yet verified, an
  unapproved safety margin, stages with no reviewed gate. Each carries a `detail`, the owner
  decision it waits on, and a `remedy`. **Blocked items never change the exit code** — being
  blocked is the correct, expected state of this repository, not a fault to assert on.

```sh
llmopt doctor --json | jq -r '.data.blocked[] | "\(.item): \(.blocked_by) — \(.remedy)"'
```

## A first session

```sh
# 1. What can this host do at all?
llmopt doctor

# 2. What would happen for a goal, and what is in the way of each method?
llmopt plan --goal improve_coding
llmopt plan --goal improve_coding --require-runnable   # non-zero when nothing can run

# 3. Dry-run it. Nothing is started.
llmopt run --goal improve_coding --dry-run --out /tmp/evidence

# 4. Exercise supervision, cancellation and teardown without a GPU or a wheelhouse.
llmopt run --goal improve_coding --execute --fake-worker --steps 5 --out /tmp/evidence
#   ...and in another terminal: kill -TERM <pid>  ->  exit 10 (cancelled), no orphan processes

# 5. Where is the local registry?
llmopt status --db /tmp/workspace/registry.db

# 6. Render the evidence that exists.
llmopt report --db /tmp/workspace/registry.db --out /tmp/evidence/report.json
llmopt schema validate report /tmp/evidence/report.json
```

There is no `llmopt register`: importing weights is an S03 operation and the spec's S12 command set
does not include it. Use the SDK (`LocalOptimizer.register`) or `examples/sdk_smoke.py` to build a
local registry to report on.

## `run`, cancellation and the fake worker

`run` is a dry run unless you pass `--execute`. With `--execute` and no `--fake-worker` it refuses,
naming the first real blocker (an unapproved licence, an empty wheelhouse, nothing routable) rather
than pretending to start.

`--fake-worker` runs a stdlib-only stand-in in its own process group under
`infrastructure.memory.supervisor`. It exists so the operational behaviour can be exercised for real
on a machine with no GPU:

* `--timeout S` — the group is torn down and the command exits `timeout` (11, retryable).
* `SIGTERM` / `SIGINT` / `Ctrl-C` — the group is torn down and the command exits `cancelled` (10).
  No orphan is left holding memory; a test asserts the process group is gone.
* `--fake-worker-mode fail|oom` — exercises the `failed` (1) and `oom` (12) paths.

It never produces, registers or promotes a model artifact, and the outcome says so.

## `promote` refuses, by design

Promotion requires **both** a PASS evaluation gate decision and a human approval bound to that
decision's exact digest (`domain.gate.can_promote`), and `promote` never creates an approval
(ADR-007). With the policy this repository ships, the safety noninferiority margin is unapproved
(owner decision **D-07**), which caps every gate at `INCONCLUSIVE` — so no candidate can reach PASS
and `promote` exits `approval_required` (7) with the precise cause:

```
promote: stopped (approval_required, exit 7)
  promotion refused: approval or gate evidence is missing
  cause: gate status is INCONCLUSIVE, not PASS (inconclusive_critical_metric)
  cause: no approval record was supplied
  next:  an independent owner or release manager approves the exact decision digest; ...
```

`rollback` needs no approval: every target was already active on the pointer and is re-verified
against the content-addressed store before the swap. Nothing is ever deleted — a rollback is a new
pointer generation.

## The Python SDK

The CLI is a thin renderer over `llm_optimizer.api.LocalOptimizer`; a test asserts both reach the
same conclusion for the same request. See [reports.md](reports.md) for the report document and
`examples/` for runnable scripts:

| example | what it shows |
|---|---|
| `examples/sdk_smoke.py` | the whole operator path end to end, including the two expected refusals |
| `examples/plan_and_explain.py` | why each method can or cannot run, for one goal |
| `examples/cli_tour.py` | executes every example printed in `--help` and reports its exit reason |
