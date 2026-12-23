# Vendor environment inventory (2026-12-23)

This is a source inspection and environment preparation record, not a licence
decision or a vendor installation claim. The catalog's `observed_license`
values are labels, and all 42 `license_decision` values remain `pending`. No
vendored code was installed, imported, built, or run. The 10 environments below
contain Python 3.12 and locally bootstrapped pip. They were created with
`python3 -m venv --without-pip environments/<repo_id>` followed by that
environment's `python -m ensurepip --default-pip`.

## Eligibility and blockers

The catalog contains 42 entries. Nine are `archive_only` and are permanently
excluded from installation regardless of licence. Among the other 33, six have
`Not established` as their observed licence and one has only a `BSD-style (repo
description)` label; these seven are excluded from the open-source candidate
set pending a real licence determination. The remaining 26 have an observed
open-source licence label. Ten have a `READY` preservation manifest and a
catalog-matched working copy, one has `INCOMPLETE_CLOSURE`, and 15 have a
`BLOCKED` preservation manifest with no catalog-matched working copy.

Every actual package install is blocked by pending licence decisions (D-05),
the absent approved wheelhouse and hashed dependency locks (D-21), and the
offline installation rules in S02. Source-tree `pip install -e` recipes in
upstream READMEs are recorded below as metadata; they are **not** approved
commands for this project's installer. A source build can execute setup code.
Worker dependencies belong in separate interpreters and never in the core.

## Prepared environments

| Repository / environment suffix | Observed licence | Upstream install route found in source or catalog | Runtime family |
|---|---|---|---|
| `vgel__repeng` | MIT | `pyproject.toml`; full source install command not verified | research / PyTorch |
| `andyzoujm__representation-engineering` | MIT | README: `pip install -e .` | research / PyTorch |
| `stanfordnlp__pyvene` | Apache-2.0 | README: `pip install pyvene` or `pip install -e .` | research / PyTorch |
| `huggingface__trl` | Apache-2.0 | README: `pip install trl`; source has `pyproject.toml` | training / PyTorch |
| `huggingface__peft` | Apache-2.0 | README: `pip install peft`; source has `pyproject.toml` | training / PyTorch |
| `axolotl-ai-cloud__axolotl` | Apache-2.0 | README: `uv pip install axolotl[deepspeed]` | training / CUDA |
| `hiyouga__llamafactory` | Apache-2.0 | README: `pip install -e .`; optional metric and DeepSpeed requirements | training / CUDA |
| `openrlhf__openrlhf` | Apache-2.0 | README: `pip install openrlhf`, with optional vLLM extras | training / CUDA |
| `arcee-ai__mergekit` | LGPL-3.0 | README: `pip install -e .` | fusion / PyTorch |
| `tanganke__fusion_bench` | MIT | README: `pip install fusion-bench` or `pip install -e .` | fusion / PyTorch |

These are dedicated *interpreter environments*, not installed vendor packages.
Use `environments/<repo_id>/bin/python` to identify each environment. Do not
run vendor entry points until its licence, dependency lock, hardware profile,
capability evidence, and stage gates have been independently approved.

The repeatable setup command is:

```sh
python3 scripts/setup_vendor_environments.py --root . --prepare-only
python3 scripts/setup_vendor_environments.py --root .
```

The first command creates any missing eligible environments. The second also
attempts offline installation through the S02 planner. It expects reviewed
decisions at `configs/licenses/decisions.json` (or `--decisions PATH`), a
per-repository lock at `dependencies/locks/<repo_id>.txt`, and matching wheels
at `dependencies/wheels/<repo_id>/`. The decisions file has a top-level
`decisions` array of `LicenseDecision.to_dict()` records, including decisions
for the repository and every locked dependency. The catalog decision must
also be approved. `BLOCKED` and incomplete source preservation yield exit 2;
the script prints a status for every catalog entry. A rerun keeps existing
environments and does not clear them.

## Other open-source-labelled candidates

| Repository | Observed licence | Preservation result | Catalog install lead |
|---|---|---|---|
| `verl-project__verl` | Apache-2.0 | `INCOMPLETE_CLOSURE`; working copy exists | dedicated install guide; recipe pin documented |
| `transformerlensorg__transformerlens` | MIT | `BLOCKED`; no catalog-matched working copy | `pip install transformer_lens` |
| `unslothai__unsloth` | Apache-2.0 / AGPL-3.0 | `BLOCKED`; no catalog-matched working copy | Core: `uv pip install unsloth --torch-backend=auto`; mixed licence needs review |
| `prateeky2806__ties-merging` | BSD-3-Clause | `BLOCKED`; no catalog-matched working copy | `requirements.txt`; older CUDA dependency documented |
| `optuna__optuna` | MIT | `BLOCKED`; no catalog-matched working copy | `pip install optuna` |
| `argilla-io__distilabel` | Apache-2.0 | `BLOCKED`; no catalog-matched working copy | `pip install distilabel` |
| `eleutherai__lm-evaluation-harness` | MIT | `BLOCKED`; no catalog-matched working copy | `pip install -e .`; backend-specific extras |
| `evalplus__evalplus` | Apache-2.0 | `BLOCKED`; no catalog-matched working copy | `pip install evalplus[vllm]` or Git |
| `livecodebench__livecodebench` | MIT | `BLOCKED`; no catalog-matched working copy | `uv pip install -e .` |
| `ukgovernmentbeis__inspect_ai` | MIT | `BLOCKED`; no catalog-matched working copy | official documentation noted; recipe not verified |
| `vllm-project__vllm` | Apache-2.0 | `BLOCKED`; no catalog-matched working copy | source installation not verified; GPU profile needed |
| `safetensors__safetensors` | Apache-2.0 | `BLOCKED`; no catalog-matched working copy | source installation not verified |
| `huggingface__accelerate` | Apache-2.0 | `BLOCKED`; no catalog-matched working copy | source installation not verified |
| `deepspeedai__deepspeed` | Apache-2.0 | `BLOCKED`; no catalog-matched working copy | native build not verified; GPU profile needed |
| `bitsandbytes-foundation__bitsandbytes` | MIT | `BLOCKED`; no catalog-matched working copy | native build not verified; GPU profile needed |
| `dao-ailab__flash-attention` | BSD-3-Clause | `BLOCKED`; no catalog-matched working copy | native build not verified; GPU profile needed |

Several shorter-name directories also exist under `vendor/`, but the catalog's
preservation manifests do not identify them as working copies for these 15
blocked entries. Their identity, revision, and closure have not been verified
against the catalog, so they were not used as install inputs.

## Excluded from the install plan

- `archive_only` (nine): `p-e-w__heretic`, `vinay-umrethe__heretic`,
  `elder-plinius__obliteratus`, `wuwangzhang1216__abliterix`,
  `tsadoq__erisforge`, `jim-plus__llm-abliteration`, `failspy__abliterator`,
  `andyrdt__refusal_direction`, `sunkencity999__blasphemer`.
- Licence not established (six other entries): `zjunlp__easyedit`,
  `naver-ai__model-stock`, `mlfoundations__task_vectors`, `yule-buaa__mergelm`,
  `ray-project__ray`, `mlflow__mlflow`.
- Licence label too vague to establish open-source status:
  `pytorch__pytorch` (`BSD-style (repo description)`).

Exclusion is from installation planning only. Preserved source and licence
notices remain unchanged.

## Route to runnable environments

1. Have the authorized human reviewer record a licence decision per repository.
   Keep the nine archive-only entries permanently excluded.
2. Resolve blocked source preservation and the incomplete closure before using
   those sources. Match every working copy to a pinned manifest and digest.
3. Approve an online wheel-acquisition run through `scripts/preserve/`; produce
   pinned, hashed locks and a compatible wheelhouse for each environment and
   hardware profile. Do not use upstream editable-install recipes in the
   offline installer.
4. Populate each dedicated environment with the S02 offline installer using
   `--no-index --require-hashes --only-binary=:all:` and its own lock and
   wheelhouse. Record the actual install result and `pip check` per environment.
5. Verify each worker and capability independently, then route a smoke request
   through the JSON worker contract. No real model run has been claimed here.
