# Provider review needed for the default coding plan

The default `improve_coding` plan names five capabilities backed by six provider
repositories. The catalog's license labels are observations, not approvals.
Every entry below currently has `license_decision: pending` and `executable: false`.

| Provider ID | Observed label in catalog | Capability |
|---|---|---|
| `argilla-io__distilabel` | Apache-2.0 | `teacher.datagen.distilabel` |
| `axolotl-ai-cloud__axolotl` | Apache-2.0 | `training.sft.axolotl` |
| `hiyouga__llamafactory` | Apache-2.0 | `training.sft.llamafactory` |
| `huggingface__trl` | Apache-2.0 | `training.sft.trl_peft` |
| `huggingface__peft` | Apache-2.0 | `training.sft.trl_peft` |
| `unslothai__unsloth` | Apache-2.0 / AGPL-3.0 | `training.sft.unsloth` |

An authorised owner or license reviewer must decide the permitted use of each
provider, including component and dependency obligations, and record the decision
in `manifests/repositories/catalog.json`. A label alone is insufficient.

After that review, each capability still requires independent evidence verification,
an isolated worker environment, a compatible model and dataset, and a supported
hardware profile. The current CLI cannot execute a real model worker. Run
`llmopt doctor` and preview the plan again after each prerequisite is addressed.
