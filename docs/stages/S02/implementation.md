# Stage S02 / Round 1 — Implementation

Stage: **S02 — Offline build and license boundary**. Role: implementation.

## 1. Existing evidence
- Base commit `5d48d7f`; this round's change is in the working tree.
- No `evidence/S01/gate.json`, and S01 has acquired no repository. Delivered under ADR-009.
- Evidence: `evidence/S02/commands.json`, `evidence/S02/tests.json`,
  `evidence/S02/unittest-verbose.log`.
- **No wheel was downloaded, no index was contacted and no worker environment was built.** The one wheel
  installed in this round is built locally by `tests/offline/s02_fixtures.py`.

## 2. Requirements and assumptions
Implements NFR-02, R-06, R-03 and FR-04 for the build boundary, under acceptance ids S02-T01 … S02-T06.
Owner decisions D-05, D-21, D-22 and D-23 remain open.

## 3. Technical analysis
Unchanged from `analysis.md`. The load-bearing properties are the four independent offline barriers, the
lock parser's refusal of anything index-reachable, and the fail-closed licence gate.

## 4. Proposed implementation
As planned. Shared file touched additively: `configs/requirements/traceability.json` (the `s02_tests`
block and S02 ids on existing requirement rows).

## 5. Actual results

### Change summary

| Area | Files | Lines |
|---|---|---|
| Build | `wheelhouse.py` (229), `lockfile.py` (151), `install_plan.py` (150), `profile.py` (106), `__init__.py` (2) | 638 |
| Security | `licenses.py` (268), `integrity.py` (90), `offline.py` (47), `__init__.py` (1) | 406 |
| Domain | `runtime.py` (291), `license.py` (167) | 458 |
| Schemas / config | `wheel_manifest.json` (64), `runtime_profile.json` (24), `license_decision.json` (25), `profiles.json` (137) | 250 |
| Tests | `test_s02_offline_build.py` (464), `s02_fixtures.py` (65) | 529 |

The non-test modules were written by an earlier agent; this round added the acceptance suite — including a
real wheel builder and a real offline install — the traceability mapping and the evidence.

### Commands actually executed
From `evidence/S02/commands.json` (Linux 6.8.0-138-generic, CPython 3.12.3, `network_mode: offline`):

| Command | Exit |
|---|---|
| `python3 -m unittest tests.offline.test_s02_offline_build` | 0 |
| `python3 -m unittest discover -s tests -t .` | 0 (was 1 before F-1 was resolved; see section 6) |

Inside the suite, these real subprocesses ran and are the substance of S02-T04:
`python3 -m venv <tmp>/venv`; `unshare -rn <venv>/bin/python -m pip install --no-index --find-links <tmp>/wheels --require-hashes --only-binary=:all: -r <tmp>/locks/core.txt` → **exit 0**;
`unshare -rn <venv>/bin/python -m pip check` → **exit 0**.

### Tests passed / failed / skipped
**42 tests, 42 passed, 0 failed, 0 skipped.** The install test skips itself (rather than failing) if
`python3 -m venv` is unavailable on the host; on this host it ran.

| ID | Status | Tests | Mandatory coverage it answers |
|---|---|---|---|
| S02-T01 | PASS | 6 | lock is pinned and hashed; 10 index/source escapes refused |
| S02-T02 | PASS | 13 | **hash and provenance for every wheel**; bad hash, wrong ABI, missing dep, sdist |
| S02-T03 | PASS | 7 | **licence review required for an executable profile** |
| S02-T04 | PASS | 8 | **clean offline install + pip check**; no hidden index or network resolution |
| S02-T05 | PASS | 7 | verified profile reports; unsupported hardware listed |
| S02-T06 | PASS | 1 | traceability |

Reviewer-named cases from the spec, and where each is covered:

| Spec case | Test |
|---|---|
| install a fixture wheel in a fresh network-disabled environment | `test_clean_offline_install_and_pip_check` |
| bad hash | `test_tampered_wheel_fails_the_hash_check`, `test_install_is_blocked_when_a_hash_does_not_match` |
| wrong ABI | `test_wrong_abi_is_reported_not_silently_skipped`, `test_wheel_compatibility_rules` |
| missing dependency | `test_missing_wheel_is_reported`, `test_install_is_blocked_when_a_wheel_is_missing` |
| missing build backend | not applicable by construction: `--only-binary=:all:` and `sdist_rejected` mean no build ever runs (`test_sdists_are_rejected`) |
| unknown licence | `test_unknown_license_blocks_execution`, `test_pending_decision_blocks_execution` |
| unsafe editable install | `-e` refused at parse time (`test_index_and_source_escapes_are_refused`) |
| no hidden index/network resolution | `test_plan_cannot_reach_an_index`, `test_environment_is_scrubbed_of_index_settings`, `test_a_plan_with_an_index_is_refused_by_the_static_guard` |

### Measured metrics vs targets
| Metric | Target | Measured |
|---|---|---|
| Offline install of a locked wheel | exit 0 | **0** |
| `pip check` after install | exit 0 | **0** |
| Installed package importable with expected value | 42 | **42** |
| Index-reachable lock constructs refused | all | **10 of 10** |
| Network namespace used for the install | if available | **yes** (`unshare -rn` works here) |
| Profiles shipped / candidate on this host | 5 / 1 | **5 / 1** (`linux-x86_64-py312-cpu`) |
| GPU profiles claimed to work here | 0 | **0** |
| Real wheels acquired by this stage | n/a | **0** |

## 6. Review findings and fixes
**F-16 · MEDIUM · manifest "signing" is an HMAC placeholder.** `integrity.py` says so in its own
`SIGNING_NOTE`, and the algorithm field is `hmac-sha256`. It proves possession of a local key, not the
identity of a signer, so it must not be presented as a signature in a release (spec S14 expects signed
manifests). Owner decision D-22; raise before S14.

**F-17 · MEDIUM · S02 is verified only against a fixture wheel.** The install path, hash checking and ABI
matching are proven, but on a 1 KB pure-Python wheel. The real dependency set (torch, vLLM, ray) is large
and native, and the GPU profiles cannot be validated on this host at all. The stage's gate asks for
"verified profile reports … no claim that all 42 builds run", and this report makes no such claim — but a
reviewer should treat S02 as *mechanism verified, content unverified*.

**F-18 · LOW · a third `IntegrityError` exists.** `infrastructure/security/integrity.IntegrityError` is a
third unrelated class with that name, after the two recorded in S01 finding F-13. The collision now spans
three subsystems. Recommend one shared type or distinct names.

**F-19 · INFO · three defective test expectations were mine, and were corrected.** (a) the licence status
enum is `APPROVED_PRIVATE_USE`/`APPROVED_REDISTRIBUTION`, not `APPROVED`; (b) `status_on_host` keys on
`gpu_detected`, and it only downgrades CUDA/ROCm profiles, so the correct assertion is "no accelerator
profile is a *candidate* without GPU evidence" rather than "all become unsupported"; (c) `size_report`
returns `total_wheel_bytes`, not `total_bytes`. No product code was changed for any of them.

**F-1 (from S03) is RESOLVED.** The preserved-source tree was relocated from `src/llm_optimizer/vendor/` to `vendor/` at the repository root on 2026-12-22 with the owner's approval, after the parallel clone stopped. `llm_optimizer.vendor` is no longer importable and the repository-wide suite is green (352 tests, exit 0).

## 7. Gate decision
**BLOCKED — pending independent review, and pending real inputs.**
`evidence/S02/gate.json` is intentionally absent.

Against this stage's gate ("Verified profile reports; unsupported hardware listed, no claim that all 42
builds run") and its mandatory coverage ("Clean offline install + pip check; license review required for
executable profile; hash and provenance for every wheel"):
- All three mandatory items are covered by passing tests, and the install one is a real subprocess run,
  not a simulation.
- Unsupported hardware is listed with a reason and never upgraded without GPU evidence; no claim is made
  about the 42 repositories, and `profiles.json` says so in its own note.
- Not satisfied: no lock, wheelhouse or worker environment exists for the real dependency set, because
  S01 has acquired nothing and no index access has been approved (D-21); the manifest signature is a
  placeholder (D-22); every catalog licence decision is still `pending` (D-05), so **no profile is
  executable today**; the change is uncommitted; and the repository-wide suite is red from F-1.
