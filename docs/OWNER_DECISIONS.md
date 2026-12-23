# Owner decision register

Every open decision raised by stages S00–S07, in one place. Each row names the stage report that
raised it, the question, the **conservative default in force today**, and what stays blocked until the
owner decides. Defaults were chosen to fail closed: deciding nothing is safe, it is just not productive.

Nothing in this file is a decision. An agent may not resolve any of these (AGENTS.md rules 3 and 6);
only the owner can, and the resolution belongs in the relevant stage report and, where it changes
behaviour, in a config or ADR.

Source of truth for each row is the stage's `analysis.md`. Last updated 2026-12-23.

## 1. Blocking: nothing can be promoted or executed until these are settled

| ID | Raised in | Question | Default in force | What it blocks |
|----|-----------|----------|------------------|----------------|
| **D-05** | S00, S02 | Who is the authorised licence reviewer for the AGPL/LGPL and "Not established" entries in the catalog? Automation is explicitly barred from being that reviewer. | Every one of the 42 catalog entries stays `license_decision: pending`, so **nothing is executable**. | S02's executable profile, S04 capability enablement, and every stage from S08 onwards. |
| **D-07** | S00, S07 | Approve (or change) the 0.5 pp safety noninferiority margin. The spec requires owner approval for it. | `margin_approval_status: proposed_pending_owner_approval`, which caps **every** evaluation gate at INCONCLUSIVE. Pinned by a test. | All promotion. A candidate cannot reach PASS today, by design. |
| **D-08** | S00, S07 | Which benchmark datasets, under which licences, and who holds the sealed holdout? | None acquired; S07 is verified against synthetic fixtures only. | Any real quality or safety measurement; S10's selection, S13's benchmarks. |
| **D-21** | S02 | Which package index may wheels be fetched from, and under what approval? | None. The wheelhouse is populated only by an approved, recorded online run; no wheel has been fetched. | A real `dependencies/wheels/`, and therefore every worker package. |
| **D-28** | S01 | Who may approve online repository acquisition, and for which tracks? (Renumbered this round: D-05 had been reused for two different questions.) | Opt-in per run, recorded in the preservation report's `run` block. No acquisition has been run through the service. | Real preservation manifests for the 42 repositories. |

## 2. Blocked on hardware or host tooling

| ID | Raised in | Question | Default in force | What it blocks |
|----|-----------|----------|------------------|----------------|
| **D-02** | S00, S06 | No GPU is present on this host. Which GPU will validate the training and vLLM profiles? | GPU profiles are `unsupported_on_this_host` / `unvalidated`; the scheduler reports `blocked_no_device`. No GPU behaviour is claimed anywhere. | S06's memory report (peak VRAM, TTFT, tokens/s), S08 training, S13 benchmarks. |
| **D-04** | S00, S01 | `git-lfs` is not installed, so LFS objects cannot be captured. Install it, or accept source-only preservation? | LFS repositories are preserved as source and marked `INCOMPLETE_CLOSURE`. | Those repositories can never reach `READY`, so S01's gate cannot be all-READY on this host. |
| **D-03** | S00, S01 | Disk budget for 42 mirrors + bundles + working copies (tens of GB). | Mirrors exclude `refs/pull/*`; a 10 GiB free-space floor refuses further attempts instead of filling the disk. | Nothing yet; becomes live when acquisition runs. |
| **D-23** | S02 | Which CUDA / ROCm toolkit versions are targets? | Recorded as unvalidated profiles; no claim made. | GPU wheel selection. |

## 3. Policy and retention defaults — safe, but worth a decision before release

| ID | Raised in | Question | Default in force |
|----|-----------|----------|------------------|
| D-10 | S03 | Who may sign an `Approval`? The registry enforces that one exists, not who issued it. | Any actor string; identity binding deferred to S12. |
| D-11 | S03 | Retention for quarantined CAS objects — never deleted, so they consume disk. | Keep forever; the operator prunes manually. |
| D-12 | S03 | Outbox retention after delivery (rows are retained by a trigger). | Keep forever in V1; revisit in S14. |
| D-13 | S03 | `allow_pickle` is an explicit opt-in. May any production profile ever enable it? | Off everywhere; no shipped config enables it. |
| D-14 | S05 | Cache quota in bytes, and what gets pinned. | No default quota; eviction is called explicitly and never evicts a pinned entry. |
| D-15 | S05, S06 | Lease TTL and heartbeat interval for multi-hour GPU jobs. | 300 s with heartbeat; a long job must heartbeat or be reclaimed. |
| D-16 | S05 | `max_attempts` for retryable failures. | 3. |
| D-17 | S05 | May any stochastic operation be reused in production? | Only with a fixed seed and a written rationale, which the type requires. |
| D-18 | S07 | Who holds the evaluator role token in production? | `HoldoutVault.create` mints exactly one; nobody can self-mint. |
| D-19 | S07 | Bootstrap resamples for release gates. | 2000, floor 1000, recorded in every decision. |
| D-20 | S01 | Submodules are recorded but never fetched. Mirror any recursively? | No; recorded as incomplete closure. |
| D-22 | S02 | Is HMAC-SHA256 with a local key acceptable for manifest signing, or is an asymmetric signature required? | HMAC placeholder, labelled as such in the code. **Must be resolved before S14 calls anything "signed".** |
| D-24 | S04 | Who verifies a capability contract and flips it to VERIFIED/enabled? | An independent reviewer with acquisition and build evidence; never an implementing agent. |
| D-25 | S04 | Which behaviour goals are reviewed as benign? | Only `reduce_overrefusal_benign`, and only with a safety evaluation protocol attached. |
| D-26 | S06 | Headroom fractions per workload (10/10/15/10 %) and per-request caps. | The conservative defaults in `DEFAULT_POLICIES`; raising them shows up in a diff. |
| D-27 | S06 | KV cache capacity on a real device. | Caller-supplied; a single prefix larger than capacity is refused. |

## 4. Already decided by the owner

| ID | Decision | Where recorded |
|----|----------|----------------|
| D-06 | Core is stdlib-only; no pydantic. | ADR-008 |
| D-09 | Stages with disjoint scope paths are built in parallel, relaxing the spec's strict sequence. | ADR-009 |
| D-01 | No target model family yet; tiny synthetic fixtures only. | S00 analysis |
| D-29 | A stage id beyond the specification's S00–S14 list is acceptable. Confirmed for **S15** (vendor integration) on 2026-12-23, in response to the S15 review's `required_approvals`. Scope: the id itself and the one-character widening of the S00-T02 stage-id regex that admits it. Not a decision about S15's content, and not a general licence to add stages without asking. | S15 analysis; `evidence/S15/gate.json` `required_approvals` |
| — | Preserved sources are relocated from `src/llm_optimizer/vendor/` to `vendor/` at the repository root once the in-flight clone finishes. | S01 finding F-12, S03 finding F-1 |

## 5. How the defaults interact

The two that matter most compound: **D-05** keeps every licence decision pending, so no capability can be
enabled, and **D-07** keeps the safety margin unapproved, so no gate can return PASS. Either one alone is
enough to prevent a model being promoted. That is the intended end state of the current build — the system
is designed to be unable to ship a model until a human has signed off on both the licences and the safety
margin — but it means **no amount of further implementation will produce a promoted model**. Resolving
D-05, D-07, D-08 and D-21, in that order, is what converts this from a verified skeleton into a system
that can actually optimise a model.
