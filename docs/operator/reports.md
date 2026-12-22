# Reports

`llmopt report` renders the evidence that **already exists** into one document validated against
`schemas/report.json`. It measures nothing, runs nothing and claims nothing: if an input is not on
this host, the report says so in the place where the measurement would have been.

```sh
llmopt report --db var/registry.db                                   # readable text
llmopt report --db var/registry.db --json                            # one cli_outcome object
llmopt report --db var/registry.db --out evidence/report.json        # the document on disk
llmopt schema validate report evidence/report.json                   # verify it yourself
```

## The absent-is-not-passing rule

Every mandatory section is **always present** in the document and carries a status:

```json
{"status": "absent", "reason": "no gate decision has been recorded for this subject; nothing has been evaluated locally"}
```

A section is never omitted and never present-but-empty, so a missing measurement cannot be mistaken
for a passing one. `schemas/report.json` makes the five sections `required`, and `[S12-T07]` asserts
that an absent section always names its cause.

## Sections

| section | what it answers | source |
|---|---|---|
| `subject` | which artifact the report is about, and the pointer generation | registry |
| `lineage` | where the subject came from, which ancestors are originals, and whether every one still verifies byte-for-byte | registry + content-addressed store |
| `skipped` | every method that did not run and exactly why (`blocked`, `rejected`, `skipped`) with its details | route trace |
| `evaluation` | the gate decision, its reject reasons and its per-metric decisions | `--gate-decision` |
| `resources` | the observed host, and per-device committed/free memory from the lease ledger | host observation + `--resources` |
| `audit` | links into the append-only audit chain behind the statements above, and any chain problem | registry |
| `blocked` | what this installation cannot do and the remedy for each item | `doctor` |
| `exit_reason_contract` | the exit-code contract in force when the report was rendered | `api.exit_reasons` |

### Where each input comes from

| option | expects | if omitted |
|---|---|---|
| `--db` | the registry database | `<root>/var/registry.db`; `subject`, `lineage` and `audit` go `absent` if it does not exist |
| `--cas` | the content-addressed store | the `artifacts/` directory beside the database; integrity is reported as not checked if it is missing |
| `--artifact` | the artifact id to report on | the artifact on the active pointer |
| `--gate-decision` | JSON from `evaluation.gates.decide(...).to_dict()` | `evaluation` goes `absent` |
| `--resources` | JSON from `ResourceScheduler.usage_report()` | only the observed host is reported; **no device memory figure is invented** |
| `--route-trace` | a saved route trace | the trace is recomputed from `configs/` for `--goal` (default `evaluate`) |

A gate decision is **re-validated** on load: the domain invariants run again, so a hand-edited
"PASS" that carries reject reasons, failing metrics, `promotion_allowed: true` or
`approval_required: false` is refused with `invalid_config` (3) instead of being rendered.

## What a report does *not* contain

* No benchmark score that was not recorded by the evaluator. No benchmark dataset has been
  acquired (owner decision **D-08**), so on this host `evaluation` is normally `absent`.
* No GPU memory figure. There is no accelerator on this host (owner decision **D-02**);
  `resources.host.gpu_detected` is `false` and no VRAM number is reported.
* No promotion recommendation. `evaluation.decisions[].promotion_allowed` is structurally `false`
  in the schema: a gate decision never promotes on its own.

## Reading one quickly

```sh
llmopt report --db var/registry.db --json \
  | jq -r '.data.report | to_entries[] | select(.value.status?) | "\(.key): \(.value.status) \(.value.reason // "")"'
```

```
subject: present
lineage: present
skipped: present
evaluation: absent no gate decision has been recorded for this subject; nothing has been evaluated locally
resources: absent no resource ledger exists for this installation; only the observed host is reported ...
audit: present
```

The same facts are printed as text when you leave `--json` off, including the lineage chain, each
skipped method with its cause, and the last audit links.
