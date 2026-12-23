# Vendor integration — handoff for coding agents (Codex, Claude, sub-agents)

Read `AGENTS.md` first; it wins over this file. This is a coordination note for the vendor
integration landed as stage **S15**, so a second agent can extend it without re-deriving the design
or re-opening a decision.

Owner of this work: the Claude session "Heretic vendor not loading". A second Claude session owns
`worker-packages/training/`, `application/{generate_candidate,select_fusion}.py` and
`infrastructure/adapters/{training,mergekit}.py`; coordinate before editing those.

## What exists now

Three joins turn a routed method into something that can actually reach vendor code:

| Question | Module | Key fact |
|---|---|---|
| **what** should run | `application/route.py` | unchanged by S15 |
| **how** it executes | `infrastructure/adapters/dispatch.py` | closed table; unknown contract raises `UndispatchedCapability` |
| **where** it may run | `infrastructure/runtime/environments.py` | deny by default; reads `manifests/runtime/environments.json` |

`application/execute_plan.py` combines them: `plan_execution()` is pure and builds a DAG where each
`shared_operation_id` is **one** node with many consumers; `CoExecutor` runs it level by level.

Entry points: `llmopt integrate --goal <goal>` and `LocalOptimizer.integrate(...)`. Both start
nothing, like `plan`.

## Rules specific to this area — do not relax any of them

1. **Never enumerate `environments/` to find an interpreter.** Nine of the twenty environments on
   this host were built by installing `archive_only` repositories and contain a full torch +
   transformers stack. Discovery would hand `environments/p-e-w__heretic` to a legitimate training
   capability, which is AGENTS.md rule 4 broken by a side door. Eligibility comes from the manifest
   and nothing else.
2. **Keep both archive-only refusals.** Identity (`repo_ids` ∩ archive-only) *and* location
   (`environments/<archive-only-id>/...`). Either alone is insufficient; `S15-T01` asserts both plus
   all nine repositories by name.
3. **Never add a fallback to `sys.executable`.** Core cannot hold torch (rule 1), so a fallback is a
   guaranteed wrong answer that looks like a working default.

   **The rule is about `sys.prefix`, not about the path.** On this host `/usr/bin/python3`,
   `environments/arcee-ai__mergekit/bin/python` and `environments/p-e-w__heretic/bin/python` all
   have realpath `/usr/bin/python3.12` — the same binary, because a venv's `bin/python` is a symlink
   to the base interpreter. **No predicate over the interpreter path can express "its own
   interpreter"**: not `resolve()`, not the unresolved path, not a root prefix. What makes an
   interpreter its own is a distinct `sys.prefix`, the tree whose `site-packages` it imports from.

   So `CoreInterpreterRefused` keys on the prefix and makes a record naming core's prefix fail to
   load. Do not replace it with a path check. Findings F-6 and F-7.

   Two guards, kept as a pair — neither is sufficient alone:
   - **closure** (test): every interpreter a resolution returns is one the manifest declared. This
     constrains the resolver's *behaviour*; it is mutation-tested.
   - **prefix** (enforced on load): no declared environment carries core's prefix. This constrains
     the manifest's *contents*.

   Venv-ness (`prefix != base_prefix`) is recorded and asserted for the current manifest but
   deliberately **not** required on load — a standalone interpreter with its own prefix satisfies
   rule 1 too, and requiring it would pre-constrain the compatibility-group environments of F-2.
4. **Do not put policy in `CoExecutor`.** It takes a `NodeRunnerPort`; `GenerateCandidate` and
   `SelectFusion` already hold the ordering (split leakage → archive-only → licence → base digest →
   resource admission → worker → base digest re-verified). A second copy is where a hole appears.
5. **Never dispatch a capability to a worker that drives a different engine.** The candidate manifest
   records the implementation it asked for; substituting one makes that manifest false evidence
   (rule 3). Add a refusal, not a redirect.
6. **Tests must not relax a gate on disk.** Build a temporary capability directory and catalog in
   `tempfile`; `configs/` and `manifests/` stay as shipped. See `_enabled_registry` in
   `tests/integration/test_s15_vendor_integration.py`.
7. **The environments are non-compliant in origin.** They came from an online source-build install
   forbidden by rules 2 and 7, before any licence decision (D-05). The manifest records that per
   entry in `provenance.compliance_note`. Do not delete that note, and do not read the manifest's
   existence as approval.

## The highest-value next pieces, in order

1. **A worker per training engine.** `training.sft.unsloth`, `training.sft.axolotl` and
   `training.sft.llamafactory` are refused as `implementation_not_driven` because
   `run_training.py` correctly drives only trl/peft. Each needs its own worker package following the
   same JSON contract. Move the capability from `REFUSALS` to `DISPATCH_TABLE` in the same change,
   and add a `DispatchKind` + `WORKER_SCRIPTS` entry.
2. **Compatibility-group environments (ADR-003).** Finding F-2: the environments are built per
   repository, while ADR-003 specifies one per compatibility group (`core`, `merge`, `train`,
   `eval`, `research`, `teacher`, `distributed` — `domain.runtime.WORKER_GROUPS`). No environment
   satisfies `training.sft.trl_peft` (trl + peft), and because one process cannot resolve imports
   across two interpreters, **adding more per-repository venvs cannot fix this**. Build a composed
   environment per compatibility group. Single change that unblocks the most capabilities.
3. **`inference.paged_kv.vllm`.** Needs a long-lived server contract, not the one-shot JSON request
   the current workers use. Design the contract before writing the worker; it also wants to become a
   *shared operation* (`generate_predictions`) so several evaluations reuse one server — the biggest
   remaining efficiency win after shared `baseline_eval`.
4. **`eval.agent.inspect_ai`, `eval.code.livecodebench`, `teacher.datagen.distilabel`.** Straight
   worker packages; none has an environment on this host yet.
5. **Unify the profile namespaces.** Finding F-3: a logical profile (`train-gpu-profile`) is still
   not a `RuntimeProfile`. Domain change; touch `domain/runtime.py` carefully.

## How to add an environment

```sh
python3 scripts/probe_environments.py            # dry run; prints what it would record
python3 scripts/probe_environments.py --write    # writes manifests/runtime/environments.json
```

The probe inspects each interpreter with `importlib.util.find_spec` and
`importlib.metadata.version` — locating modules and reading `dist-info`, never importing vendor
code — and skips every archive-only repository before any subprocess starts. Add a repository's
import names to `PROVIDES` if it is new. Commit the manifest; it is the reviewed artifact.
`environments/` itself is gitignored, so a fresh clone resolves to `interpreter_missing` until the
probe is re-run.

## Verifying a change here

Run the suite under **both** interpreters on this host. `python3` is a 3.14 uv build and
`/usr/bin/python3` is 3.12; a round-1 defect here was green under one and red under the other.

```sh
python3 -m unittest tests.integration.test_s15_vendor_integration   # 38 tests
python3 -m unittest discover -s tests -t .                          # 838 tests, must stay green
/usr/bin/python3 -m unittest discover -s tests -t .                 # run BOTH interpreters
PYTHONPATH=src python3 -m llm_optimizer doctor                      # core purity + blocked items
PYTHONPATH=src python3 -m llm_optimizer integrate --goal merge_compatible
```

To prove a worker genuinely reaches its vendor rather than merely type-checking, run it under the
vendor's interpreter with a read-only fixture and confirm the traceback bottoms out inside
`environments/<repo>/lib/.../site-packages/<vendor>/`. `evidence/S15/vendor-runs.json` records the
runs done this way, including the one that completed (repeng, `reason_code: OK`) and the ones that
are honestly `NOT_RUN`.
