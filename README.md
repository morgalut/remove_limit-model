# LLM Optimizer (local-first SDK) — spec V2.0

Status: **under construction, and deliberately unable to promote a model.** This is a verified skeleton,
not a working optimizer. No model has been trained, merged or evaluated, and no benchmark number exists
anywhere in this repository.

```bash
# run every test (stdlib only, offline, no network)
python3 -m unittest discover -s tests -t .

# the CLI, without installing
PYTHONPATH=src python3 -m llm_optimizer --help
PYTHONPATH=src python3 -m llm_optimizer doctor --offline
PYTHONPATH=src python3 -m llm_optimizer catalog list --track preferred

# regenerate a stage's evidence from a real run
python3 scripts/stage_evidence.py S03 tests.unit.test_s03_cas_registry
```

## Where things stand

| Stage | What exists | Tests |
|-------|-------------|-------|
| S00 | Requirements, ADRs, schemas, policy, 42-repo catalog, CLI skeleton | 28 |
| S01 | Preservation service: mirror, bundle, snapshot, working copy, restore | 25 |
| S02 | Offline build boundary: hashed locks, wheelhouse, licence gate | 42 |
| S03 | Immutable CAS, SQLite registry, audit chain, crash recovery | 66 |
| S04 | Capability registry and intent router | 51 |
| S05 | Computation DAG, semantic keys, singleflight cache | 50 |
| S06 | Resource scheduler, KV isolation, worker teardown | 39 |
| S07 | Independent evaluator and fail-closed safety gates | 51 |
| S08–S14 | **Not started.** Blocked on GPU hardware, licence decisions and real wheels. | — |

Per-stage detail is in `docs/stages/SXX/{analysis,implementation}.md`; the commands and exit codes behind
every claim are in `evidence/SXX/`. **No stage has a passing gate**: `evidence/SXX/gate.json` is written
only by an independent reviewer, and none exists yet.

## Two things to read before anything else

- **`AGENTS.md`** — the non-negotiable rules. Core is stdlib-only, offline by default, evidence is never
  fabricated, archive-only research repositories are preserved as source and never executed, and no agent
  approves its own gate.
- **`docs/OWNER_DECISIONS.md`** — 28 open decisions with the conservative default in force for each.
  Two of them (the licence reviewer, D-05, and the safety noninferiority margin, D-07) each independently
  prevent any model from being promoted. That is intended, and it means further implementation alone will
  not produce a promoted model.

## Layout

```
src/llm_optimizer/     core: stdlib only, no torch/transformers/numpy/pydantic (ADR-001, ADR-008)
  domain/              value objects and invariants; persistent identity is canonical JSON + SHA-256
  ports/               Protocols the adapters implement
  application/         use cases (register, promote, restore, route)
  infrastructure/      adapters: persistence, compute, memory, preservation, build, security
  evaluation/          scorers, statistics, holdout custody, gates
tests/                 unit, contract, concurrency, recovery, offline, performance
manifests/, archive/, vendor/   preserved sources (gitignored; never imported, never executed)
configs/, schemas/, migrations/, docs/, evidence/, scripts/
```

The implementation contract is the unmodified specification; see `DESIGN.md`.
