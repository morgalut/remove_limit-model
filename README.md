# LLM Optimizer

Local-first Python 3.12 SDK and CLI for planning, generating, evaluating, and managing model candidates. The implementation contract is [DESIGN.md](DESIGN.md); repository rules are in [AGENTS.md](AGENTS.md).

## Run it from this checkout

From the repository root, with Python 3.12 or newer:

```bash
# Show commands and current blockers.
PYTHONPATH=src python3 -m llm_optimizer --help
PYTHONPATH=src python3 -m llm_optimizer doctor

# Preview which capabilities match a goal and which workers could serve them.
PYTHONPATH=src python3 -m llm_optimizer plan --goal improve_coding
PYTHONPATH=src python3 -m llm_optimizer integrate --goal improve_coding

# Preview a run without starting a worker.
PYTHONPATH=src python3 -m llm_optimizer run --goal improve_coding --dry-run

# Run the offline, stdlib fake worker to check process supervision.
PYTHONPATH=src python3 -m llm_optimizer run --goal improve_coding --execute --fake-worker
```

For the guided terminal menu, run:

```bash
PYTHONPATH=src python3 -m llm_optimizer.cli.options --root . --interactive
```

If the project has been installed in a virtual environment, use its `llmopt` and `llmopt-options` commands instead. See [the operator guide](docs/operator/cli.md) for all options and exit codes.

## What runs today

`plan` and `integrate` are read-only. `run` defaults to a dry run. The `--fake-worker` option starts a stdlib test process; it produces no model artifact. A real `llmopt run --execute` currently reports why execution is blocked. It does not dispatch a vendor worker.

The SDK also has `LocalOptimizer.register` for importing a local model and `LocalOptimizer.run_candidate` for dispatching an independently enabled, pinned TRL/PEFT training capability. The latter verifies local training data, resolves an isolated interpreter, admits resources, and registers a candidate with lineage. There is no CLI command that turns entered model details into an automatic vendor run yet. See the [vendor dispatch handoff](docs/operator/vendor-dispatch.md).

At this checkout, the catalog has 42 repositories and 18 capability contracts, with **zero executable repositories and zero enabled capabilities**. Heretic and the other archive-only repositories are preserved as source and never run. No real vendor-backed model training, merge, evaluation, or promotion is claimed. License decisions, capability verification, approved offline dependencies, hardware, and evaluation approvals still block a real run. `doctor` reports the current blockers.

## Tests

```bash
python3 -m unittest discover -s tests -t .
```

Tests use the Python standard library and run offline. Synthetic subprocess fixtures test the integration path; passing tests do not establish that a real vendor model run succeeded.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/llm_optimizer/` | Stdlib-only domain, application services, CLI, and adapters |
| `worker-packages/` | Isolated subprocess entry points for supported vendor backends |
| `configs/capabilities/` | Capability contracts and execution status |
| `manifests/repositories/`, `vendor/`, `archive/` | Repository catalog and preserved source |
| `manifests/runtime/` | Declared worker environments |
| `docs/stages/`, `evidence/` | Stage reports and observed evidence |

The [owner decisions](docs/OWNER_DECISIONS.md) and [provider review list](docs/operator/provider-review.md) identify approvals still needed for real execution.
