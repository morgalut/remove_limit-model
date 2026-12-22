# Stage S02 / Round 1 — Analysis

Stage: **S02 — Offline build and license boundary**. Prerequisite per spec: S01.
Scope paths: `dependencies/locks/`, `dependencies/wheels/`, `manifests/runtimes/`, `licenses/`, `sbom/`,
`worker-packages/`.

## 1. Existing evidence
- Base commit `5d48d7f`; S02's code was written by an earlier agent and is on disk.
- `evidence/S01/gate.json` does **not** exist, and S01 has acquired **no repository**, so S02's real
  input — local vendored sources to inventory and build — does not exist yet. Delivered under ADR-009.
- Host observed 2026-12-22: Linux 6.8.0-138-generic x86_64, CPython 3.12.3, glibc 2.39, pip 24.0,
  `unshare -rn` available, **no NVIDIA GPU**.
- `configs/profiles/profiles.json` ships five profiles: `linux-x86_64-py312-cpu` (candidate),
  `linux-x86_64-py312-cuda` (unsupported_on_this_host), `linux-x86_64-py312-rocm`,
  `wsl2-x86_64-py312-cuda`, `macos-arm64-py312-metal` (all unvalidated).
- **No wheel has been downloaded and no worker environment has been built.** `dependencies/locks/`,
  `dependencies/wheels/` and `worker-packages/` do not exist. Everything verified in this round uses a
  wheel this stage's own test fixtures build locally with `zipfile`.

## 2. Requirements and assumptions
Objective: isolated, reproducible runtime profiles and a complete local dependency inventory, with a
licence boundary that fails closed.

| Requirement | Why it lands in S02 |
|---|---|
| NFR-02 | No network access in offline mode / dry run |
| R-06 | Reproducibility: pinned wheels and hashes |
| R-03 | Memory/runtime profiles per worker group |
| FR-04 | Merge/distillation only when licensed |

Acceptance ids: **S02-T01 … S02-T06**.

Out of scope: acquiring wheels from an index (needs owner approval and network), building native
extensions, and GPU validation (no GPU on this host).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-05 (open from S00) | Who is the authorised licence reviewer for AGPL/LGPL/"Not established" entries? | Every catalog entry stays `license_decision: pending`, so **nothing is executable**. Automation is explicitly barred from being the reviewer. |
| D-21 | Which index, and under what approval, may wheels be fetched from? | None; the wheelhouse is populated only by an approved, recorded online run. |
| D-22 | Is HMAC-SHA256 with a local owner key acceptable for manifest signing, or is an asymmetric signature required before release? | HMAC placeholder, labelled as such in the code's own note. Must be resolved before S14. |
| D-23 | Which CUDA/ROCm toolkit versions are targets? | Recorded as unvalidated profiles; no claim made. |

## 3. Technical analysis

### The offline boundary is enforced in four independent places
No single mechanism is trusted, because a leaked index URL would silently break reproducibility:
1. **The lock parser** refuses, at parse time, anything that could reach an index or build from source:
   `--index-url`, `--extra-index-url`, `-f/--find-links`, `-e`, `-r`, `-c`, direct references
   (`name @ url`), URL/VCS/path requirements, per-requirement options, unpinned versions, non-sha256
   hashes, and duplicate projects.
2. **The pip argv** uses `--no-index --require-hashes --only-binary=:all:` against a local
   `--find-links` directory, with the lock as the only requirement source.
3. **The environment** is scrubbed of every `PIP_*` and proxy variable, `PIP_CONFIG_FILE` is pointed at
   `os.devnull` so a user or site `pip.conf` cannot add an index, and proxies are set to a black-hole
   address.
4. **A network namespace** (`unshare -rn`) when available, so there is no egress at all.

`assert_no_hidden_index` re-checks 2 and 3 immediately before execution, so a plan mutated after
construction still cannot run. The code's own note states that environment variables are *not* a security
sandbox — that honesty is asserted by a test.

### Wheel identity and provenance
A wheel is accepted only if: it is a `.whl` (sdists are rejected — no build at install time), its
filename parses, its project and version are in the lock, its sha256 is one of the lock's hashes for that
project, and its tags are compatible with the profile's interpreter ABI, OS, architecture and libc. An
incompatible wheel is reported as `abi_incompatible` against the project rather than silently ignored, so
"no wheel was installed" can never look like success. Every wheel in a signed manifest must additionally
carry a provenance origin from a fixed set, a `source_ref`, and for `local-build` a `build_recipe`.

### Licence gate
`evaluate_license_gate` is fail-closed per purpose: a missing decision is an unknown licence and is
blocked. Private use and redistribution are distinct approvals, so packaging something privately does not
authorise shipping it. `requires_legal_review` flags GPL/LGPL/AGPL, non-commercial markers, unknown
identifiers and mixed licensing. Decisions name a human reviewer; a set of automation identities
(including "claude" and "codex") is rejected outright, which is the right place for that rule.

### Risks
- **HMAC is not a signature** (D-22). It proves the manifest was produced by a holder of the local key,
  not by a named party; a release must not rely on it.
- **No wheels exist yet**, so the install path is proven only on a fixture. Real wheels (torch, vLLM) are
  large native builds whose ABI compatibility cannot be validated on this host for GPU profiles.
- **The licence scanner is lexical**: it classifies licence files by name and text markers and produces
  *candidates*, never decisions.
- **GPU profiles can never become candidates here**, so any gate that requires a validated GPU profile is
  blocked on hardware, not on code.

### Budget
The S02 suite creates one virtual environment and installs one tiny wheel; it runs in about 5 seconds and
needs no network.

## 4. Proposed implementation
Files: `infrastructure/build/{lockfile,wheelhouse,install_plan,profile}.py`,
`infrastructure/security/{licenses,integrity,offline}.py`, `domain/{runtime,license}.py`,
`schemas/{wheel_manifest,runtime_profile,license_decision}.json`, `configs/profiles/profiles.json`,
tests in `tests/offline/{s02_fixtures,test_s02_offline_build}.py`.

Planned commands (offline, non-destructive): the S02 suite — which really does create a venv and run
`pip install --no-index` plus `pip check` — and the repository-wide discover run.

Rollback: tests and reports only; no wheelhouse or worker environment was created outside a temporary
directory.

## 7. Gate decision
**Analysis complete.** See `implementation.md`. `evidence/S02/gate.json` is deliberately absent.
