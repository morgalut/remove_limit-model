# worker-packages/

Heavy libraries live **only** here (AGENTS.md rule 1, ADR-003). Each package is a separate
subprocess with its own interpreter and its own pinned wheelhouse; nothing under
`src/llm_optimizer/` imports any of it, and `[S00-T04]` fails the build if that ever changes.

A worker talks to the core over a JSON contract on stdin/stdout — never by import. The core decides
*whether* work may run (licences, archive-only refusal, split separation, admission); a worker only
*does* the work and reports a `reason_code`.

## Status on this machine

| Package | Needs | Status here |
|---------|-------|-------------|
| `training/` | torch, transformers, trl, peft (+ optional unsloth), a CUDA GPU | **NOT_RUN** — no GPU, no wheelhouse |
| `fusion/` | torch, safetensors, mergekit | **NOT_RUN** — no wheelhouse |
| `inference/` | torch, vLLM | **NOT_RUN** — no GPU, no wheelhouse |

`NOT_RUN` is a measured fact, not a disclaimer: this host has no NVIDIA GPU (owner decision D-02)
and no wheel has been acquired (D-21), so none of these packages has ever executed. No report in
this repository claims a result from any of them.

## Running one, on a machine with a GPU

1. Resolve the licence decisions first (D-05). A worker refuses to start without them, because the
   core refuses to dispatch to it.
2. Build the wheelhouse for the package's profile and verify it:
   `python3 -m llm_optimizer.infrastructure.build.wheelhouse` via the S02 tooling, then
   `scripts/preserve/…` for the sources. Nothing is fetched automatically.
3. Create the venv and install offline, exactly as `[S02-T04]` does:
   `pip install --no-index --find-links <wheelhouse> --require-hashes --only-binary=:all: -r <lock>`
4. Run the worker with its JSON request on stdin:
   `python3 worker-packages/training/run_training.py < request.json > result.json`

The request and result schemas are `schemas/worker_request.json` and `schemas/worker_result.json`.
A worker that cannot honour a request returns a `reason_code` and a detail string; it never guesses,
never falls back to a different method, and never writes outside the `output_dir` it was given.

## Rules every worker follows

- **Read-only source.** The base model is mounted read-only; a worker that writes to it is a defect.
  The core re-verifies the base digest after every run and rejects the result if it moved (ADR-005).
- **No network.** Workers run under the same offline environment as the install step.
- **No archive-only code.** The nine abliteration repositories in the catalog are preserved as
  source and are never imported, built or executed by any worker.
- **Deterministic where claimed.** A worker that reports a fixed seed must honour it; the cache keys
  the result on that seed (S05), so a lie here corrupts reuse.
