# AGENTS.md — rules for every coding agent (Claude, Codex, sub-agents)

Authoritative design: `LLM_Optimizer_Engineering_Specification_V2_EN.html` (spec V2.0,
sha256 `cf782ec57fe1cc49e7dbdf7325b3ee4f3b15bb4c04a60c6c9609a567c2e8692b`). `DESIGN.md` points to it.
If this file and the spec disagree, the spec wins; record the conflict in your stage report.

## Hard rules (non-negotiable)
1. **Core stays pure.** Nothing under `src/llm_optimizer/` may import torch, transformers, numpy,
   pydantic or any vendored package (ADR-001, ADR-008). Core is Python 3.12 stdlib only.
   Heavy libraries run only inside `worker-packages/*` subprocesses with their own interpreter.
2. **Offline by default.** No network calls in core, tests or CLI. Online acquisition happens only
   in `scripts/preserve/` with explicit owner approval, recorded in evidence.
3. **Never fabricate evidence.** Record only commands you actually ran, with real exit codes.
   Unknown → `null` / `NOT_RUN` / `BLOCKED`. Never claim a build, clone, test or metric you didn't observe.
4. **Archive-only repositories never execute.** Tracks are in `manifests/repositories/catalog.json`.
   `archive_only` entries (refusal-direction/abliteration research) are preserved as source only:
   never imported, built, installed, registered as capabilities, or run. No workflow removes model safeguards.
5. **Immutability.** Originals, CAS objects, snapshots and evidence are never overwritten. New attempt = new record.
6. **No relaxed gates.** Do not lower thresholds in `configs/policies/`, expose holdout data to optimizers,
   or self-approve a stage gate. Only an independent reviewer writes `evidence/SXX/gate.json` with PASS.
7. **Do not execute vendored code** during preservation (no hooks, no builds, no `pip install -e vendor/...`).
8. **No secrets** in code, logs, prompts, manifests or CAS.

## Conventions
- Tests: stdlib `unittest`. Run `python3 -m unittest discover -s tests -t .` from repo root.
  Test classes/docstrings carry IDs like `[S03-T01]`; map them in `configs/requirements/traceability.json`.
- Persistent identity: `llm_optimizer.domain.canonical.digest_of` (canonical JSON + SHA-256). Never `hash()`.
- Errors: use `llm_optimizer.domain.errors.ReasonCode`; only OOM/TIMEOUT are retryable.
- Schemas live in `schemas/*.json` and use only keywords supported by
  `llm_optimizer.infrastructure.schema_validation` (it raises on unknown keywords).
- Configs are JSON (valid YAML 1.2) so core needs no YAML parser.
- CLI (`src/llm_optimizer/cli/main.py`) registers only implemented commands; keep `IMPLEMENTED_COMMANDS` in sync.
- Stay inside your stage's scope paths. Shared files (`domain/artifacts.py`, `domain/canonical.py`,
  `domain/errors.py`, `ports/__init__.py`, `cli/main.py`) change only additively and only when required.

## Vendor integration (stage S15)
Before touching capability -> worker -> interpreter wiring, read
`docs/agents/VENDOR_INTEGRATION_HANDOFF.md`. Two rules from it that are easy to break by accident:
never enumerate `environments/` to find an interpreter (nine of them were built from archive-only
source and hold a full torch stack), and never add a `sys.executable` fallback for a worker (core
can never hold torch, so the default would always be wrong).

## Stage deliverables (per spec section 17)
`docs/stages/SXX/{analysis,implementation,review}.md`, `evidence/SXX/{commands,tests}.json`, and
`evidence/SXX/gate.json` (reviewer only). Use the standard report sections 1–7 from the spec.
