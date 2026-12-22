# Stage S06 / Round 1 — Analysis

Stage: **S06 — Resource scheduler and memory engine**. Prerequisites per spec: S02, S03, S05.
Scope paths: `infrastructure/memory/`, `worker-packages/inference/`, `configs/profiles/`,
`tests/performance/`.

## 1. Existing evidence
- Base commit `a3accca`. **Unlike S01–S05 and S07, no S06 code existed**; this stage was written from
  scratch in this round.
- Prerequisite gates for S02, S03 and S05 do not exist, though all three have passing suites in this
  tree. Delivered under ADR-009.
- `migrations/0001_initial.sql` already defines a `resource_leases` table (lease_id, holder, resource,
  amount, acquired_at, heartbeat_at, expires_at, released_at) from S00, so S06 builds on the existing
  schema rather than adding a migration.
- `configs/profiles/profiles.json` (S02) lists one candidate profile on this host and four unvalidated or
  unsupported accelerator profiles.
- **This host has no GPU.** Every GPU-related claim in this stage is therefore either a fixture result or
  an explicit blocked status. No real VRAM, TTFT or tokens/s figure is produced.

## 2. Requirements and assumptions
Objective: manage GPU, RAM and NVMe safely, and integrate inference-only paged KV.

| Requirement | Why it lands in S06 |
|---|---|
| R-03 | Memory efficiency: profile peaks, no overcommit, no stale leases |
| R-02 | Unique candidate work: no KV reuse across different weights |
| NFR-05 | Machine-readable resource contracts |

Acceptance ids: **S06-T01 … S06-T06**.

Out of scope: a real paged-attention implementation (that lives in the vLLM worker package), GPU
validation (no device), and training itself (S08).

### Unknowns requiring an owner decision
| ID | Question | Assumption used |
|----|----------|-----------------|
| D-02 (open from S00) | No GPU is present, so GPU profiles cannot be validated. | GPU paths report `blocked_no_device`; no GPU behaviour is claimed. |
| D-15 (open from S05) | Lease TTL for multi-hour GPU jobs. | 300 s default with heartbeat; a long job must heartbeat. |
| D-26 | Headroom fractions per workload (10 % / 10 % / 15 % / 10 %) and per-request caps. | The defaults in `DEFAULT_POLICIES`; they are conservative, and raising them is visible in review. |
| D-27 | KV cache capacity on a real device. | Caller-supplied; the cache refuses a single prefix larger than its capacity. |

## 3. Technical analysis

### Three rules pushed into the type system
1. **Overcommit is not representable.** `MemoryPolicy` has a headroom fraction and a maximum share of a
   device, and no field that allows exceeding `total_bytes`. The one field that could weaken this,
   `allow_unknown_estimates`, raises if set to true — it exists only so that a future relaxation shows up
   as a deliberate change in a diff rather than as a silent default.
2. **An unknown estimate is not admissible.** `ResourceRequest.estimate_source` is `measured`,
   `estimated` or `unknown`, and `unknown` is refused at admission. The alternative — treating an unknown
   as zero — is how overcommit happens in practice.
3. **A KV entry is bound to its weights.** `KvCacheKey` digests the weights digest, tokenizer digest,
   adapter digest, dtype, prefix digest and scope. Cross-weight reuse is not prevented by a check that
   could be forgotten; the key simply does not match.

### Admission
Admission is one `BEGIN IMMEDIATE` transaction over `resource_leases`, so two concurrent admissions
cannot both fit into the same free space — the second sees the first's row. Committed bytes are computed
from live leases, never from a device query, so the accounting is the same on a host with no GPU.
Admission is all-or-nothing across GPU, host RAM and disk: a request that cannot place every resource
reserves none.

A **training** request takes its GPU exclusively: it cannot be admitted while any other tenant holds that
device, and once admitted no other lease may join it. With several GPUs the exclusive one is skipped and
another is used.

### Leases, staleness and teardown
Leases carry a TTL and are reclaimed when expired; an expired lease holds nothing, and its holder can no
longer heartbeat it. Worker processes run in their own process group (`start_new_session=True`) and are
torn down with SIGTERM then SIGKILL, so a hung worker's grandchildren cannot keep holding device memory
after the lease is gone. The scheduler treats "exited" and "was killed" identically: in both cases the
lease is released and the memory is accounted free.

### OOM recovery
`record_oom` releases the reservation and records the observed peak against the work's semantic key, so
`next_request_after_oom` asks for more than what actually failed rather than repeating the same guess.
This is the one place where a *measured* number enters the system, and it is recorded as `measured`.

### Risks
- **The scheduler is an accountant, not an enforcer.** It tracks what workers *said* they would use. A
  worker that exceeds its lease will still OOM the device. Real enforcement needs cgroups or per-process
  device limits; that is not implemented and must not be assumed.
- **No GPU here**, so the exclusive-lease and KV paths are proven only against fixture devices.
- **Wall-clock TTLs**: a backwards clock jump can expire a live lease early. The consequence is a
  re-admission, not corruption, because the scheduler holds no device state.

### Budget
Pure stdlib and SQLite; the suite uses fake devices and injected clocks and runs in about 4 seconds. The
only real subprocesses are short `python3 -c` workers for the teardown tests.

## 4. Proposed implementation
New files: `domain/resources.py`, `infrastructure/memory/{__init__,scheduler,kv_cache,supervisor}.py`,
tests in `tests/performance/test_s06_scheduler.py`. No migration is added; the existing
`resource_leases` table is used.

Planned commands (offline, non-destructive): the S06 suite and the repository-wide discover run.

Rollback: new modules and tests only.

## 7. Gate decision
**Analysis complete.** See `implementation.md`. `evidence/S06/gate.json` is deliberately absent.
