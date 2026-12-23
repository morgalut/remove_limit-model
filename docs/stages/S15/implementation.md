# S15 — Vendor integration: implementation

## 1. What was built

| Path | Role |
|---|---|
| `src/llm_optimizer/infrastructure/runtime/environments.py` | Capability → interpreter. Deny by default; archive-only refused by identity **and** by path. Pure function of manifest + catalog. |
| `src/llm_optimizer/infrastructure/adapters/dispatch.py` | Capability → worker package. Closed table; an undecided contract raises rather than defaulting. |
| `src/llm_optimizer/application/execute_plan.py` | `plan_execution` (pure) builds the shared-work DAG; `CoExecutor` runs it level by level through an injected `NodeRunnerPort`. |
| `worker-packages/behavior/run_control_vector.py` | Drives repeng for a style control vector. |
| `worker-packages/evaluation/run_eval.py` | Drives lm-eval / EvalPlus; refuses the holdout split. |
| `scripts/probe_environments.py` | Writes the runtime manifest. Probes with `find_spec` + `importlib.metadata`; never imports vendor code; skips archive-only before any subprocess. |
| `manifests/runtime/environments.json` | The reviewed manifest: 11 environments, 9 archive-only explicitly excluded. |
| `tests/integration/test_s15_vendor_integration.py` | 41 tests, S15-T01 … S15-T06. |

Additive changes to shared files: `api/session.py` (`integrate`), `cli/main.py` (`integrate` command
+ `IMPLEMENTED_COMMANDS`), `docs/operator/cli.md`, `configs/requirements/traceability.json`,
and the one-character stage-id regex widening in `tests/unit/test_s00_bootstrap.py`.

## 2. Results actually observed

All commands below were run; exit codes are real. Full records in `evidence/S15/commands.json`,
`evidence/S15/tests.json` and `evidence/S15/vendor-runs.json`.

```
python3 -m unittest discover -s tests -t .              exit 0   838 tests, 0 failures
python3 -m unittest tests.integration.test_s15_...      exit 0    41 tests, 0 failures
/usr/bin/python3 -m unittest discover -s tests -t .     exit 0   838 tests, 0 failures
python3 scripts/probe_environments.py                   exit 0    11 environments, 9 excluded
llmopt doctor                                           exit 0    12 checks pass, 6 items blocked
llmopt integrate --goal merge_compatible                exit 0    nothing routable (licence gate)
```

**Resolution coverage.** 7 of 18 capabilities now bind to a real interpreter on this host:
`behavior.style.repeng`, `eval.general.lm_eval` and the five `merge.*`. The other eleven report a
reason: four `profile_not_served` (the training capabilities need an accelerator this host lacks)
and seven `no_environment_for_providers`.

**Shared work.** For five routable merge methods over one base model the plan produces two shared
nodes with five consumers each — `saved_executions: 8`, i.e. seven operations instead of fifteen —
and one level holding all five units, so they overlap rather than queue.

**Vendor execution, measured not asserted.**

* `merge.linear.mergekit` driven through the core's own `SubprocessFusionWorker` under
  `environments/arcee-ai__mergekit/bin/python` reached `mergekit/merge.py` and failed only on the
  fixture having no weights. Config translation, JSON contract and exception→`ReasonCode` mapping
  are exercised end to end.
* `behavior.style.repeng` **completed**: `reason_code: OK`, a 352-byte `control_vector.gguf` written
  by real repeng against a locally built 2-layer random-weight GPT-2 (no network, no pretrained
  download). The weights are random so the vector is meaningless as a style direction — what this
  demonstrates is the execution path, not a model improvement. Nothing was evaluated, gated,
  registered or promoted.

## 3. Findings

**F-1 — repeng's documented keyword does not exist.** `ControlVector.train`'s docstring names
`max_batch_size`; the installed 0.5 signature of `read_representations`, which it forwards to, takes
`batch_size`. Passing the documented name raises `TypeError`. The worker is pinned to the signature
and the discrepancy is noted at the call site. A reminder that vendor prose is not a contract.

**F-2 — the environments deviate from ADR-003 (raised to MEDIUM by review).** The first framing of
this finding — "one environment per repository does not match multi-provider capabilities" —
undersold it. ADR-003 specifies a worker environment per **compatibility group** (`core`, `merge`,
`train`, `eval`, `research`, `teacher`, `distributed`; `domain.runtime.WORKER_GROUPS`), not one per
repository. The twenty environments on this host are per-repository, which is a deviation from an
accepted ADR, not merely an awkward layout.

Why the framing matters: one process cannot resolve imports across two interpreters, so
`training.sft.trl_peft` (trl + peft) cannot be satisfied by *any* number of additional
per-repository venvs. The remedy is a **composed environment per compatibility group**. Stated the
weaker way, someone could reasonably try to fix it by installing more repositories, which cannot
work and would repeat the install route rules 2 and 7 forbid. The resolver reports
`no_environment_for_providers` so the gap is visible rather than silently half-configured.

**F-3 — the logical/host profile namespaces are still two namespaces.** The manifest records the
join per environment rather than inferring it at call time (S12 F-2), but a logical profile is still
not a `RuntimeProfile`. Unifying them is a domain change.

**F-4 — `environments/` is gitignored, the manifest is not.** Correct, but it means a fresh clone
resolves every capability to `interpreter_missing` until the probe is re-run. The resolver reports
that distinctly rather than as "no environment", so the remedy is legible.

**F-5 — the evaluation worker's delegating call is unexercised.** Refusals are tested; lm-eval is
never actually invoked, because no protocol or benchmark exists (D-08). Recorded `NOT_RUN`.

**F-6 — the core-interpreter guard test did not test its property (found by review, fixed).**
`S15-T02` originally asserted that a resolved interpreter differs from `sys.executable` by comparing
`Path(...).resolve()` on both. A venv's `bin/python` is a symlink to the base interpreter, so
`resolve()` collapses every legitimate venv *and* `sys.executable` onto the same file: the check
could not distinguish a correct answer from the forbidden one. It passed in this checkout only
because the runner is a 3.14 uv build while the environments are 3.12; under `/usr/bin/python3` it
failed for correct behaviour. A check that cannot fail for the right reason is worse than one that
is absent, because it reads as coverage.

Replaced with a closure assertion: every interpreter a resolution returns is one the manifest
declared. That constrains the *resolver's behaviour*, survives symlinks, and was mutation-tested —
forcing `resolve` to return `sys.executable` makes it fail cleanly.

Two narrower tests were added alongside — the running interpreter is absolute and an absolute
interpreter is refused on sight, and an interpreter whose relative path climbs out with `..` is
refused. The second closed a real hole, **reachable in two ways, not one**: `EnvironmentRecord`
rejected absolute paths but accepted `environments/../../usr/bin/python3`. That defeats the
portability check, and it independently defeats the archive-only **location** check, which keys on
the literal prefix `environments/<archive-only-id>/` — a traversal reaches heretic's tree without
ever matching that prefix. Either route alone would have been sufficient to get an unapproved
interpreter into a resolution.

**F-7 — closure is necessary but not sufficient; the real property is the prefix (found by review,
implemented).** Review pressed on whether closure is the strongest available statement of rule 1,
and it is not. Measured on this host:

```
/usr/bin/python3                            prefix=/usr                      realpath=/usr/bin/python3.12
environments/arcee-ai__mergekit/bin/python  prefix=<repo>/environments/...   realpath=/usr/bin/python3.12
environments/p-e-w__heretic/bin/python      prefix=<repo>/environments/...   realpath=/usr/bin/python3.12
```

All three are the **same binary**. No predicate over the interpreter path — resolved, unresolved or
root-prefixed — can express "its own interpreter", which is the deeper reason the original test could
not work. What differs is `sys.prefix`: the tree whose `site-packages` the process imports from.
AGENTS.md rule 1 says heavy libraries run only in a subprocess with "their own interpreter", and what
makes one *its own* is a distinct prefix, not a distinct executable file.

So the probe now records `prefix` and `base_prefix` as each interpreter reports them, and
`CoreInterpreterRefused` makes a record that names core's prefix **fail to load** — in
`load_environments` and again for records injected in code. This is enforcement, not assertion, and
it is host-dependent by design: a manifest valid where core runs from one prefix is correctly refused
where core runs from an environment the manifest declares. Verified by running the resolver *from
inside* `environments/arcee-ai__mergekit`, which refuses that entry and only that entry.

One deliberate divergence from the reviewer's proposal: venv-ness (`prefix != base_prefix`) is
**recorded and asserted for the current manifest but not required on load**. A standalone
interpreter with its own prefix — a separate CPython install, a conda environment — satisfies rule 1
equally well, and requiring venv-ness would pre-constrain how the compatibility-group environments of
F-2 may be built, which is the same mistake as hard-coding `environments/` as the only root. The
load-time rule is the weaker, truer one: the prefix must differ from core's.

Closure and prefix are kept as a pair. Closure constrains what the resolver may return; the prefix
check constrains what the manifest may contain. Neither alone is sufficient.

## 4. The runner port is unwired

Stating this in the words review asked for, because "vendor integration landed" could otherwise be
read as end to end: **`CoExecutor`'s `NodeRunnerPort` is not wired to `GenerateCandidate` or
`SelectFusion` in this change.** S15 demonstrates resolution, dispatch and shared-operation
collapsing; it does **not** demonstrate execution under the policy ordering those two services own.
The port is tested against fakes, not against the real implementations, so that integration risk is
deferred rather than retired.

The wiring is deliberately a separate change, and it should not be done before the owner decides on
the archive-only remediation: wiring execution onto an environments tree built by installing the
archive-only nine would build on top of the thing under review.

## 5. What this stage did not do

No gate was relaxed, no licence decision recorded, no capability enabled, no `gate.json` written, no
archive-only repository imported, built, installed, registered or run. The integration is complete
and still refuses to execute in the shipped configuration.

Prerequisites before any of it can run for real, in order: a per-repository licence decision (D-05),
independent capability verification, a compliant offline wheelhouse and hashed locks replacing the
non-compliant environments (D-21), an evaluation protocol and benchmark data (D-08), an approved
safety margin (D-07), and hardware for the GPU profiles (D-02).
