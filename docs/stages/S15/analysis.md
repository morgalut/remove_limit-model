# S15 — Vendor integration: analysis

## 1. Scope and specification basis

**Goal.** Make the preserved vendor code reachable from the project's own code, and make several
methods run together without repeating the work they share.

**Specification basis.** This stage is a **project extension beyond the specification's S00–S14
stage list**, recorded here as required by AGENTS.md ("If this file and the spec disagree, the spec
wins; record the conflict in your stage report"). The spec does not define an S15. Nothing here
contradicts it: the work implements joins the spec implies but leaves unassigned —
section 09 (routing and shared operations), section 11 (drive the pinned upstream provider, do not
reimplement it) and section 07 (one isolated worker environment per runtime profile). The S12
implementation report already recorded the unreconciled profile namespaces as finding **F-2**; this
stage resolves it.

One guard test was widened to accept the new stage id (`tests/unit/test_s00_bootstrap.py`,
`S00-T02`: `^S(0[0-9]|1[0-4])-T\d{2}$` → `^S(0[0-9]|1[0-5])-T\d{2}$`). The test's purpose — every
requirement carries well-formed test ids — is unchanged.

**Owner confirmation (D-29, 2026-12-23).** The S15 review recorded the stage id as a LOW finding and
put owner confirmation in `evidence/S15/gate.json` `required_approvals` rather than deciding it —
correctly, since widening a guard to admit one's own new work is exactly what a reviewer should
surface. The owner has confirmed the id and the regex widening. Recorded in
`docs/OWNER_DECISIONS.md` section 4.

What the confirmation covers and does not: it settles **the stage id and that one regex change**. It
is not a decision about S15's content, it does not clear the stage's gate (still INCONCLUSIVE
pending the reviewer's own re-run), and it is not standing permission to add further stages without
asking.

## 2. The defect this stage addresses

Before this stage, no routed method could reach vendor code, for three separate reasons. Each had
to be fixed; fixing any two would have left the chain broken.

1. **No interpreter binding.** A capability contract names `provider_repo_ids` and a *logical*
   `runtime_profile_id` (`train-gpu-profile`). The subprocess adapters take a bare `python=`
   argument defaulting to `sys.executable` — the core interpreter, which by rule 1 can never hold
   torch. Nothing joined the two, so the default was always wrong and always silently so.
2. **No worker binding.** Eleven of eighteen capability contracts had no executable code path at
   all, and nothing said which. A capability could be fully routable and simply do nothing.
3. **No reachable entry point.** `GenerateCandidate` and `SelectFusion` were constructed only in
   tests. The CLI's `run` started either nothing or a stdlib fake worker.

A fourth problem was structural rather than missing, and review sharpened its framing: the
environments on this host are built **per repository**, while ADR-003 specifies one per
**compatibility group** (`core`, `merge`, `train`, `eval`, `research`, `teacher`, `distributed`).
`training.sft.trl_peft` declares `huggingface__trl` **and** `huggingface__peft`; the trl environment
has no peft and the peft environment has no trl. A resolver that picked "an environment providing
one of the providers" would run that capability half-configured, and because one process cannot
resolve imports across two interpreters, no number of additional per-repository venvs can fix it.
The remedy is a composed environment per compatibility group. See finding F-2.

## 3. Threats considered, and what was done about them

**An archive-only interpreter hosting a legitimate capability.** This is the serious one, and it was
raised by the parallel review session. Nine catalogued repositories are `archive_only`
(refusal-direction / abliteration research). Several of their environments on this host hold a
complete torch + transformers stack — `environments/p-e-w__heretic` contains torch 2.16.0 and
transformers 5.24.1. The capability registry refuses such a repository as a **provider**, but
nothing stopped one being used as a **host interpreter**: a resolver that discovered interpreters
and asked "which distributions does this satisfy" would have found heretic's environment a perfectly
good home for a training or evaluation capability.

Mitigation, deny-by-default rather than filter-after-discovery:

* An interpreter is eligible **only** because a reviewed manifest entry names it. There is no
  discovery pass over `environments/` anywhere in the resolver.
* `load_environments` refuses an entry that *names* an archive-only `repo_id`, and separately
  refuses one whose *interpreter path* lies inside an archive-only repository's environment
  directory. Identity and location are checked independently, because either alone can be wrong — a
  mislabelled entry could otherwise smuggle heretic's interpreter through by not mentioning it.
* `EnvironmentResolver` re-applies both refusals to records injected in code, so a caller that
  bypasses the manifest cannot bypass the policy.
* `scripts/probe_environments.py` filters the nine out before any subprocess starts.
* `S15-T01` asserts all nine by name, so the test fails loudly if the set ever shifts.

**A second policy path.** `GenerateCandidate.execute` holds a deliberate ordering: split-leakage
check, capability executable/archive-only check, licence gate, base-digest verification, resource
admission, then the worker, then the base digest re-verified and the result rejected if it moved.
Re-deriving that inside a new executor would create a second path, and the second path is where a
hole eventually appears. `CoExecutor` therefore owns **no** policy: it takes a `NodeRunnerPort` and
the existing services implement it.

The cost of that choice, stated plainly: **the port is unwired in this stage.** Nothing here
executes under the ordering those services own, and the port is exercised against fakes rather than
against the real implementations. S15 establishes resolution, dispatch and shared-work collapsing,
not end-to-end execution. See implementation.md section 4.

**Running one engine under another's name.** `training.sft.unsloth`, `training.sft.axolotl` and
`training.sft.llamafactory` all have contracts, and the training worker drives trl. Dispatching them
to it would make the candidate manifest claim a provenance that is not true. They are refused as
`implementation_not_driven`, which is also what the worker itself now does.

**Relaxing a gate to observe execution.** Tests that need an enabled capability build a temporary
capability directory and catalog in `tempfile`; the shipped `configs/` and `manifests/` are never
written. A test that had to relax a gate on disk would be relaxing it for everyone.

## 4. Design

Three joins, each in one place:

| Question | Answered by |
|---|---|
| **what** should run | `application/route.py` — unchanged |
| **how** it executes | `infrastructure/adapters/dispatch.py` — capability → worker package |
| **where** it may run | `infrastructure/runtime/environments.py` — capability → interpreter |

`application/execute_plan.py` combines them into an `ExecutionPlan` over the existing `domain.dag`,
and `CoExecutor` runs it level by level. The efficiency comes from `RouteTrace.shared_operations`,
which routing already computed and nothing consumed: a shared operation becomes one node with many
consumers, so five merge methods over one base model run `load_safetensors_index` and `baseline_eval`
once each rather than five times each — two operations instead of ten, measured as
`saved_executions: 8` and asserted by `S15-T04`.

Planning is pure and starts nothing, so a plan can be diffed without a process ever existing.

## 5. Deviations and limits

* **S15 is not a specification stage** (section 1 above).
* **The interpreters are non-compliant in origin.** All twenty `environments/*` venvs were created
  by `scripts/setup_vendor_environments.py --online-fallback`, an online source-build install that
  AGENTS.md rules 2 and 7 forbid, before any licence decision existed (D-05). This stage records
  eleven of them in a manifest and refuses the nine archive-only ones. **Recording is not
  approval**: execution stays blocked by the licence and capability-verification gates, and the
  manifest's `provenance.compliance_note` says so per entry.
* **Nothing was unblocked.** No `license_decision` was changed, no `execution_status` was enabled, no
  threshold in `configs/policies/` was touched, and no `gate.json` was written by the implementer.
  `llmopt integrate --goal merge_compatible` still reports that nothing is routable. That is the
  correct outcome: the mechanism is complete while the gates stay shut, and that is precisely the
  difference between this stage and the commit that installed the archive-only nine.
* **Four capabilities still have no worker** (`eval.code.livecodebench`, `eval.agent.inspect_ai`,
  `inference.paged_kv.vllm`, `teacher.datagen.distilabel`) and three need one per engine
  (Unsloth, Axolotl, LLaMA-Factory). All seven are explicit refusals, not gaps.
* **The evaluation worker has never been run against a benchmark** (D-08). Its refusal paths are
  tested; the delegating call is not. Recorded as `NOT_RUN` in `evidence/S15/vendor-runs.json`.
