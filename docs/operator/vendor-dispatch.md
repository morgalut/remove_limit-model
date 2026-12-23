# Vendor dispatch handoff

This note records the integration boundary for the other chat working in this repository.

`LocalOptimizer.run_candidate` now connects a registered model to the existing S08
`GenerateCandidate` service and its subprocess training adapter. It accepts a pinned
`CandidateSpec`, local dataset paths, human license decisions, a known resource
estimate and scheduler, and an output directory. Claude's runtime environment
resolver selects the isolated interpreter from the reviewed manifest. The adapter checks each local training file against
the digest in the spec before starting the worker; the worker checks it again on receipt.
A successful result is imported into
CAS and registered with lineage to the base. Promotion still requires the normal gate and
approval.

The SDK's candidate run currently uses the training bindings in Claude's dispatch table:
`training.sft.trl_peft` and `training.preference.trl_peft`. The worker calls TRL and PEFT
inside its subprocess. It does not substitute that backend for Axolotl, LLaMA-Factory,
or Unsloth. The CLI's
`run --execute` route is unchanged and does not call `run_candidate`.

The shipped catalog has zero executable providers and all capability contracts are
disabled pending independent verification. This host has no offline wheelhouse or GPU.
The new path was tested with a local subprocess fixture; no real vendor training or
model quality result is claimed. Heretic and the other archive-only repositories remain
source archives and must never be dispatched.

A read-only registry/dispatch inventory on this checkout found 10 capabilities with a
worker-package binding (five fusion, two training, two evaluation, one behavior), four
with no worker package, three whose implementation is not driven by the training
worker, and one using the core search alternative. Environment resolution found seven
declared matches, seven without a provider-complete environment, and four whose
declared environment does not serve the required logical profile. A resolved
interpreter alone does not enable execution; the catalog and capability gates still
block every shipped capability.

For a real run after the prerequisite decisions and installations, the caller must:

1. Register the verified base model through `LocalOptimizer.register`.
2. Supply a `CandidateSpec` whose implementation exactly matches the enabled and pinned
   capability contract, with train-only dataset bindings and their actual SHA-256 hashes.
3. Supply `dataset_paths` keyed by dataset ID and reviewed `LicenseDecision` objects for
   the capability and datasets.
4. Record a reviewed compatibility-group interpreter in
   `manifests/runtime/environments.json`; it must serve all providers in the capability.
   The spec's `runtime_id` must equal that environment's ID.
5. Provide a training `ResourceRequest` with a known estimate and an S06
   `ResourceScheduler` for admission and release.
6. Call `run_candidate`; evaluate the registered candidate separately before promotion.

The next integration work is provider-specific worker packages for the other eligible
capabilities, a verified dataset snapshot service, and an operator command that derives
candidate specs from model details and a route trace. Those pieces must continue to fail
closed until their evidence and dependencies are available.
