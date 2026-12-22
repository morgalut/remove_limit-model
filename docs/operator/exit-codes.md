# Exit codes

`llmopt` ends with one of a closed, documented set of exit codes. The code alone is enough to tell
*why* a command stopped — you never have to parse a message to find out. The table is part of the
CLI compatibility contract: **codes are append-only and a code keeps its meaning across versions.**

Print the live table at any time with `llmopt contract` (or `llmopt contract --json`). The table
below is generated from the same source, `llm_optimizer.api.exit_reasons`, and a test
(`[S12-T11]`) fails if this file and the code disagree.

| code | reason | `ReasonCode` | retryable | means |
|---|---|---|---|---|
| 0 | `ok` | `OK` | no | the command completed |
| 1 | `failed` | `FAILED_TEST` | no | a check the command performs did not hold |
| 2 | `usage` | — | no | the command line could not be parsed, or an argument is unknown |
| 3 | `invalid_config` | — | no | a config, policy or evidence file is missing, unreadable or invalid |
| 4 | `unsupported_objective` | `UNSUPPORTED_MODEL` | no | the requested goal or model is not a reviewed, supported one |
| 5 | `license_blocked` | `LICENSE_BLOCKED` | no | a licence decision is missing or not approved |
| 6 | `offline_missing_dep` | `OFFLINE_MISSING_DEP` | no | a local dependency is absent and offline mode never fetches it |
| 7 | `approval_required` | — | no | a PASS gate decision and a human approval bound to it are required and were not found |
| 8 | `integrity_error` | `INTEGRITY_ERROR` | no | stored bytes do not match their recorded digest |
| 9 | `not_found` | — | no | the artifact, pointer, trial or registry named does not exist locally |
| 10 | `cancelled` | `CANCELLED` | no | the operator cancelled the run; the worker group was torn down |
| 11 | `timeout` | `TIMEOUT` | yes | the run exceeded its timeout and the worker group was torn down |
| 12 | `oom` | `OOM` | yes | the run ran out of device or host memory |
| 13 | `policy_refused` | — | no | the request is refused by policy and no option makes it run |
| 14 | `nothing_runnable` | — | no | the plan is valid but no method is runnable on this host today |

Codes 126, 127 and 128+n are left to the shell and are never used by `llmopt`. A test
(`[S12-T01]`) asserts that.

## `ReasonCode` and the blank cells

Where a `ReasonCode` is given it is the worker error taxonomy value from
`llm_optimizer.domain.errors` (spec section 08), so a CLI failure and a worker failure describing
the same thing carry the same name. Six exit reasons have no worker equivalent — a worker cannot
have a usage error, an unreadable config, a missing approval, a missing artifact, a policy refusal
or an empty plan — and report `reason_code: null`. That is deliberate: `ReasonCode` is pinned by
`schemas/worker_result.json`, so S12 does not extend it. See `docs/stages/S12/implementation.md`
finding **F-1**.

## Retryable

Only `timeout` and `oom` are retryable, matching `domain.errors.TRANSIENT_REASONS`. Every other
reason means the same request will fail the same way until something changes; the `remedy` field
says what.

## Using them in a script

```sh
llmopt plan --goal improve_coding --require-runnable --json > plan.json
case $? in
  0)  echo "a method is runnable" ;;
  5)  echo "waiting on a licence decision"; jq -r '.causes[]' plan.json ;;
  13) echo "refused by policy"; jq -r '.message' plan.json ;;
  *)  echo "see $(jq -r '.remedy' plan.json)" ;;
esac
```

With `--json`, stdout carries **exactly one** `cli_outcome` object, successful or not:

```json
{
  "schema_version": 1,
  "kind": "cli_outcome",
  "command": "promote",
  "ok": false,
  "exit_code": 7,
  "exit_reason": "approval_required",
  "reason_code": null,
  "retryable": false,
  "summary": "a PASS gate decision and a human approval bound to it are required and were not found",
  "message": "promotion refused: approval or gate evidence is missing",
  "causes": ["gate status is INCONCLUSIVE, not PASS (inconclusive_critical_metric)"],
  "remedy": "an independent owner or release manager approves the exact decision digest; ...",
  "data": {"...": "command-specific"}
}
```

Without `--json`, a successful outcome is printed on stdout and a refusal on stderr, so
`llmopt ... > out.txt` keeps the failure visible in your terminal.
