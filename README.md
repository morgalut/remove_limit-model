# LLM Optimizer (local-first SDK) — spec V2.0

Status: **under construction**. Not a working optimizer yet. See `docs/stages/` for per-stage status.

```bash
# run tests (stdlib only, offline)
python3 -m unittest discover -s tests -t .
# CLI without installing
PYTHONPATH=src python3 -m llm_optimizer --help
PYTHONPATH=src python3 -m llm_optimizer doctor --offline
PYTHONPATH=src python3 -m llm_optimizer catalog list --track preferred
```

Read `AGENTS.md` before contributing. Archive-only research repositories are preserved as source only and are never executed.
