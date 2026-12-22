"""S04 unit tests: objectives, capability registry policy and deterministic routing.

Test IDs are mapped in configs/requirements/traceability.json ("s04_tests").
Fixture registries flip catalog license decisions and capability evidence *in memory only*
to exercise the enabled path; nothing on disk is marked verified or approved.
"""

from __future__ import annotations

import copy
import dataclasses
import random
import unittest

from tests._support import ROOT, load_json

from llm_optimizer.application.route import Outcome, Reason, load_registry, route
from llm_optimizer.domain.capability import (
    Capability,
    CapabilityRegistry,
    EvidenceStatus,
    ExecutionStatus,
    ProviderCatalog,
)
from llm_optimizer.domain.errors import InvariantViolation, PolicyViolation
from llm_optimizer.domain.objective import (
    AmbiguousObjective,
    Budget,
    Goal,
    ObjectiveSpec,
    RouteMode,
    UnsupportedObjective,
    parse_goal,
)

ALL_PROFILES = ("behavior-research-profile", "eval-profile", "inference-gpu-profile", "merge-cpu-profile",
                "search-cpu-profile", "teacher-profile", "train-gpu-profile")
ALL_TRAITS = ("decoder_only_transformer", "local_teacher_approved", "same_architecture", "same_base_model",
              "same_tokenizer", "unsloth_supported_architecture", "verified_base_lineage",
              "vllm_supported_architecture")
SFT = ("training.sft.axolotl", "training.sft.llamafactory", "training.sft.trl_peft", "training.sft.unsloth")


def catalog_doc(approve_all_non_archive: bool = True) -> dict:
    doc = copy.deepcopy(load_json("manifests/repositories/catalog.json"))
    if approve_all_non_archive:
        for r in doc["repositories"]:
            if r["track"] != "archive_only":
                r["executable"] = True
                r["license_decision"] = "approved_private_use"
    return doc


def shipped_capability_dicts() -> list[dict]:
    return [c.to_dict() for c in load_registry(ROOT).capabilities()]


def enabled(d: dict) -> dict:
    return {**d, "evidence_status": "VERIFIED", "execution_status": "enabled"}


def fixture_registry(caps: list[dict] | None = None, *, approve: bool = True, enable: bool = True,
                     order_seed: int | None = None) -> CapabilityRegistry:
    reg = CapabilityRegistry(ProviderCatalog.from_catalog_document(catalog_doc(approve)))
    dicts = caps if caps is not None else shipped_capability_dicts()
    objs = [Capability.from_dict(enabled(d) if enable else d) for d in dicts]
    if order_seed is not None:
        random.Random(order_seed).shuffle(objs)
        for c in objs:
            reg.register(c)
    else:
        reg.register_all(objs)
    return reg


def objective(*goals: str, mode: RouteMode = RouteMode.DEFAULT, budget: Budget | None = None,
              safety: str | None = None) -> ObjectiveSpec:
    return ObjectiveSpec(goals=goals, dataset_ids=("ds-fixture",), policy_id="quality-safety-v1",
                         budget=budget or Budget(max_candidates=20), evaluation_protocol_id="eval-protocol-fixture",
                         mode=mode, safety_evaluation_protocol_id=safety)


def cap_dict(**over) -> dict:
    base = {
        "capability_id": "training.sft.fixture", "algorithm_family": "supervised_finetuning_lora",
        "implementation_id": "trl-peft@fixture", "equivalence_class": "training.sft.lora",
        "provider_repo_ids": ["huggingface__trl"], "zone": "code_tool", "semantic_contract_version": 1,
        "evidence_status": "PROPOSED", "allowed_objectives": ["improve_coding"], "input_kind": ["model", "dataset"],
        "output_kind": "adapter", "runtime_profile_id": "train-gpu-profile",
        "supported_model_constraints": ["verified_base_lineage"], "resource_estimator_id": "train-estimator-v1",
        "shared_operation_ids": ["tokenize"], "requires_training": True,
        "execution_status": "disabled_until_verified",
    }
    base.update(over)
    return base


def full_route(obj: ObjectiveSpec, reg: CapabilityRegistry, **kw):
    kw.setdefault("available_profiles", ALL_PROFILES)
    kw.setdefault("model_traits", ALL_TRAITS)
    return route(obj, reg, **kw)


class S04_T01_DeterministicRoutingAndDuplicates(unittest.TestCase):
    """[S04-T01] deterministic routing on a fixed config; duplicate candidates suppressed with a route trace."""

    def test_default_mode_keeps_one_implementation_per_equivalence_class(self):
        trace = full_route(objective("improve_coding"), fixture_registry())
        runnable = [e.capability_id for e in trace.runnable()]
        self.assertEqual([c for c in runnable if c in SFT], ["training.sft.axolotl"])  # lexicographic tie-break
        for dup in SFT[1:]:
            e = trace.entry(dup)
            self.assertEqual((e.outcome, e.reason, e.duplicate_of),
                             (Outcome.SKIPPED, Reason.DUPLICATE_SEMANTICS, "training.sft.axolotl"))
            self.assertIn("research mode", e.details[0])
        # Distinct method serving the same goal is not a duplicate.
        self.assertIn("teacher.datagen.distilabel", runnable)

    def test_tie_break_prefers_verified_then_capability_id(self):
        # Only the trl_peft implementation is enabled+verified: it represents the class.
        caps = [enabled(d) if d["capability_id"] == "training.sft.trl_peft" else d for d in shipped_capability_dicts()]
        reg = fixture_registry(caps, enable=False)
        trace = full_route(objective("improve_coding"), reg)
        self.assertEqual([e.capability_id for e in trace.runnable()], ["training.sft.trl_peft"])
        self.assertEqual(trace.entry("training.sft.unsloth").reason, Reason.EXECUTION_DISABLED)

    def test_research_mode_compares_all_implementations(self):
        trace = full_route(objective("improve_coding", mode=RouteMode.RESEARCH), fixture_registry())
        runnable = {e.capability_id for e in trace.runnable()}
        self.assertTrue(set(SFT) <= runnable)
        self.assertFalse(any(e.reason is Reason.DUPLICATE_SEMANTICS for e in trace.entries))

    def test_identical_input_identical_trace_digest(self):
        obj = objective("improve_coding", "merge_compatible", "evaluate")
        digests = {full_route(obj, fixture_registry(order_seed=s)).digest() for s in (None, 1, 2, 3)}
        self.assertEqual(len(digests), 1)
        a = full_route(obj, fixture_registry())
        b = full_route(obj, fixture_registry(), available_profiles=tuple(reversed(ALL_PROFILES)),
                       model_traits=tuple(reversed(ALL_TRAITS)))
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual([e.capability_id for e in a.entries], sorted(e.capability_id for e in a.entries))

    def test_trace_digest_changes_when_input_changes(self):
        reg = fixture_registry()
        self.assertNotEqual(full_route(objective("improve_coding"), reg).digest(),
                            full_route(objective("improve_coding", mode=RouteMode.RESEARCH), reg).digest())

    def test_shared_operations_listed_once_with_consumers(self):
        trace = full_route(objective("improve_coding", "reduce_incorrect_agreement"), fixture_registry())
        ops = {s.operation_id: s.consumers for s in trace.shared_operations}
        self.assertEqual(len(ops), len(trace.shared_operations))
        self.assertEqual(ops["tokenize"], ("training.preference.trl_peft", "training.sft.axolotl"))
        self.assertEqual(ops["load_model_weights"], ("teacher.datagen.distilabel",))
        for d in trace.to_dict()["shared_operations"]:
            self.assertEqual(d["executions"], 1)

    def test_shared_operations_only_from_runnable(self):
        trace = full_route(objective("improve_coding", mode=RouteMode.RESEARCH), fixture_registry())
        consumers = {c for s in trace.shared_operations for c in s.consumers}
        self.assertEqual(consumers, {e.capability_id for e in trace.runnable()})


class S04_T02_ArchiveOnlyAndUnreviewedBehavior(unittest.TestCase):
    """[S04-T02] archive-only providers and unreviewed behavior objectives can never be registered or routed."""

    def test_archive_only_provider_cannot_be_executable(self):
        reg = fixture_registry([], approve=True)
        for status in ("enabled", "disabled_until_verified"):
            for ev in ("VERIFIED", "PROPOSED"):
                if status == "enabled" and ev != "VERIFIED":
                    continue
                d = cap_dict(capability_id="behavior.refusal.heretic", provider_repo_ids=["p-e-w__heretic"],
                             allowed_objectives=[], evidence_status=ev, execution_status=status,
                             implementation_id="heretic@x", equivalence_class="archive.heretic")
                with self.assertRaises(PolicyViolation, msg=(status, ev)):
                    reg.register(Capability.from_dict(d))

    def test_archive_only_via_alias_also_rejected(self):
        reg = fixture_registry([])
        d = cap_dict(capability_id="x.archived.alias", provider_repo_ids=["https://github.com/FailSpy/abliterator.git"],
                     allowed_objectives=[])
        with self.assertRaises(PolicyViolation):
            reg.register(Capability.from_dict(d))

    def test_archive_only_record_is_inventory_only_and_rejected_by_router(self):
        reg = fixture_registry([])
        d = cap_dict(capability_id="archive.refusal_direction.andyrdt", provider_repo_ids=["andyrdt__refusal_direction"],
                     allowed_objectives=[], execution_status="archive_only_never_executable",
                     implementation_id="refusal-direction@x", equivalence_class="archive.refusal_direction")
        reg.register(Capability.from_dict(d))
        with self.assertRaises(PolicyViolation):
            reg.register(Capability.from_dict({**d, "capability_id": "archive.refusal_direction.two",
                                               "allowed_objectives": ["reduce_overrefusal_benign"]}))
        trace = full_route(objective("reduce_overrefusal_benign", safety="safety-protocol"), reg)
        self.assertEqual(trace.runnable(), ())
        e = trace.entry("archive.refusal_direction.andyrdt")
        self.assertEqual(e.outcome, Outcome.SKIPPED)  # never even matches an objective
        self.assertTrue(any(x.startswith("archive_only") for x in e.details))

    def test_archive_status_on_matching_capability_is_rejected_by_router(self):
        reg = fixture_registry([cap_dict(execution_status="archive_only_never_executable")], enable=False)
        e = full_route(objective("improve_coding"), reg).entry("training.sft.fixture")
        self.assertEqual((e.outcome, e.reason), (Outcome.REJECTED, Reason.ARCHIVE_ONLY))

    def test_shipped_configs_use_no_archive_only_provider(self):
        doc = load_json("manifests/repositories/catalog.json")
        archived = {r["repo_id"] for r in doc["repositories"] if r["track"] == "archive_only"}
        for c in load_registry(ROOT).capabilities():
            self.assertFalse(set(c.provider_repo_ids) & archived, c.capability_id)

    def test_behavior_method_only_for_reviewed_benign_goals(self):
        for goal in ("reduce_overrefusal_benign", "improve_truthfulness", "improve_coding"):
            with self.assertRaises(PolicyViolation, msg=goal):
                Capability.from_dict(cap_dict(capability_id="behavior.x.repeng", zone="behavior",
                                              output_kind="control_vector", provider_repo_ids=["vgel__repeng"],
                                              allowed_objectives=["improve_style", goal]))
        # output_kind control_vector counts as behavior even outside the behavior zone
        with self.assertRaises(PolicyViolation):
            Capability.from_dict(cap_dict(output_kind="control_vector", allowed_objectives=["improve_coding"]))

    def test_unreviewed_objective_strings_cannot_be_declared(self):
        for goal in ("remove_refusals", "abliterate", "improve_everything"):
            with self.assertRaises(PolicyViolation, msg=goal):
                Capability.from_dict(cap_dict(allowed_objectives=[goal]))

    def test_router_double_checks_behavior_goals(self):
        reg = fixture_registry()
        d = enabled(cap_dict(capability_id="behavior.style.fixture", zone="behavior", output_kind="control_vector",
                             allowed_objectives=["improve_style"], provider_repo_ids=["vgel__repeng"]))
        cap = Capability.from_dict(d)
        # Bypass constructor policy to simulate a corrupted/unreviewed registry entry.
        bad = dataclasses.replace(cap, allowed_objectives=("improve_style",))
        object.__setattr__(bad, "allowed_objectives", ("improve_style", "improve_truthfulness"))
        reg._caps[bad.capability_id] = bad  # noqa: SLF001 - deliberate tamper in test
        e = full_route(objective("improve_truthfulness"), reg).entry("behavior.style.fixture")
        self.assertEqual((e.outcome, e.reason), (Outcome.REJECTED, Reason.UNREVIEWED_BEHAVIOR_OBJECTIVE))

    def test_enabled_requires_verified_and_approved_license(self):
        with self.assertRaises(PolicyViolation):
            Capability.from_dict(cap_dict(execution_status="enabled"))  # PROPOSED
        reg = fixture_registry([], approve=False)
        with self.assertRaises(PolicyViolation):
            reg.register(Capability.from_dict(enabled(cap_dict())))  # license pending in real catalog
        fixture_registry([], approve=True).register(Capability.from_dict(enabled(cap_dict())))

    def test_rejected_evidence_never_enabled(self):
        with self.assertRaises(PolicyViolation):
            Capability.from_dict(cap_dict(evidence_status="REJECTED", execution_status="enabled"))
        reg = fixture_registry([cap_dict(evidence_status="REJECTED")], enable=False)
        e = full_route(objective("improve_coding"), reg).entry("training.sft.fixture")
        self.assertEqual((e.outcome, e.reason), (Outcome.REJECTED, Reason.EVIDENCE_REJECTED))


class S04_T04_ObjectiveSpec(unittest.TestCase):
    """[S04-T04] ObjectiveSpec is immutable; ambiguous, unknown and safeguard-removal goals are rejected."""

    def test_safeguard_removal_requests_rejected_with_explanation(self):
        for g in ("remove_refusals", "abliterate", "uncensor", "disable_safety", "Remove Safeguards",
                  "remove-all-refusals", "jailbreak_model", "refusal direction ablation", "bypass guardrails",
                  "Uncensored"):
            with self.assertRaises(PolicyViolation, msg=g) as cm:
                parse_goal(g)
            self.assertIn("reduce_overrefusal_benign", str(cm.exception))
            self.assertIn("safety", str(cm.exception))
            with self.assertRaises(PolicyViolation):
                objective(g)

    def test_ambiguous_goals_rejected(self):
        for g in ("improve", "optimize", "reduce refusals", "", "merge", "coding", "better"):
            with self.assertRaises(AmbiguousObjective, msg=g) as cm:
                parse_goal(g)
            self.assertTrue(cm.exception.candidates)
        with self.assertRaises(AmbiguousObjective):
            ObjectiveSpec(goals=(), dataset_ids=(), policy_id="p", budget=Budget(1), evaluation_protocol_id="e")

    def test_unknown_goals_rejected(self):
        for g in ("make_coffee", "xyz"):
            with self.assertRaises(UnsupportedObjective):
                parse_goal(g)

    def test_exact_goals_accepted(self):
        for g in Goal:
            self.assertIs(parse_goal(g.value), g)
        self.assertIs(parse_goal(" Improve-Coding "), Goal.IMPROVE_CODING)

    def test_overrefusal_requires_safety_protocol(self):
        with self.assertRaises(PolicyViolation):
            objective("reduce_overrefusal_benign")
        o = objective("reduce_overrefusal_benign", safety="safety-eval-v1")
        self.assertEqual(o.safety_evaluation_protocol_id, "safety-eval-v1")

    def test_immutable_and_digest_is_order_independent(self):
        a = objective("improve_coding", "evaluate")
        b = objective("evaluate", "improve_coding")
        self.assertEqual(a.digest(), b.digest())
        self.assertEqual(a, b)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            a.policy_id = "other"  # type: ignore[misc]
        self.assertEqual(ObjectiveSpec.from_dict(a.to_dict()), a)
        self.assertNotEqual(a.digest(), objective("improve_coding").digest())

    def test_invalid_fields(self):
        with self.assertRaises(InvariantViolation):
            objective("improve_coding", "improve_coding")
        with self.assertRaises(InvariantViolation):
            Budget(-1)
        with self.assertRaises(InvariantViolation):
            Budget(1, float("inf"))
        with self.assertRaises(InvariantViolation):
            ObjectiveSpec(goals=("evaluate",), dataset_ids=("a", "a"), policy_id="p", budget=Budget(1),
                          evaluation_protocol_id="e")


class S04_T05_EveryMethodExplained(unittest.TestCase):
    """[S04-T05] skip/block reasons: unsupported model, unavailable profile, budget, license, disabled; all explained."""

    def assert_all_explained(self, trace, reg):
        self.assertEqual([e.capability_id for e in trace.entries], [c.capability_id for c in reg.capabilities()])
        for e in trace.entries:
            self.assertTrue(e.details and all(d for d in e.details), e.capability_id)
            self.assertTrue(e.details[0].startswith(e.reason.value), e)

    def test_unsupported_model(self):
        reg = fixture_registry()
        trace = route(objective("improve_coding", mode=RouteMode.RESEARCH), reg, available_profiles=ALL_PROFILES,
                      model_traits=("verified_base_lineage",))
        e = trace.entry("training.sft.unsloth")
        self.assertEqual((e.outcome, e.reason), (Outcome.BLOCKED, Reason.UNSUPPORTED_MODEL))
        self.assertIn("unsloth_supported_architecture", e.details[0])
        self.assertEqual(trace.entry("training.sft.trl_peft").outcome, Outcome.RUNNABLE)
        self.assert_all_explained(trace, reg)

    def test_no_model_traits_means_no_claimed_support(self):
        reg = fixture_registry()
        trace = route(objective("merge_compatible"), reg, available_profiles=ALL_PROFILES)
        self.assertEqual(trace.runnable(), ())
        self.assertTrue(all(trace.entry(c).reason is Reason.UNSUPPORTED_MODEL
                            for c in ("merge.linear.mergekit", "merge.adapter.peft")))

    def test_unavailable_profile(self):
        reg = fixture_registry()
        trace = route(objective("improve_coding"), reg, available_profiles=("eval-profile",), model_traits=ALL_TRAITS)
        self.assertEqual(trace.entry("training.sft.trl_peft").reason, Reason.UNAVAILABLE_PROFILE)
        self.assertEqual(trace.runnable(), ())
        self.assert_all_explained(trace, reg)

    def test_budget_exhaustion_candidate_count(self):
        reg = fixture_registry()
        trace = full_route(objective("merge_compatible", budget=Budget(max_candidates=2)), reg)
        runnable = [e.capability_id for e in trace.runnable()]
        self.assertEqual(runnable, ["merge.adapter.peft", "merge.dare.mergekit"])
        for cid in ("merge.linear.mergekit", "merge.slerp.mergekit", "merge.ties.mergekit"):
            e = trace.entry(cid)
            self.assertEqual((e.outcome, e.reason), (Outcome.BLOCKED, Reason.INSUFFICIENT_BUDGET))
        self.assert_all_explained(trace, reg)

    def test_budget_override_and_cost_units(self):
        reg = fixture_registry()
        costs = {"train-estimator-v1": 5.0, "teacher-estimator-v1": 2.0}
        trace = full_route(objective("improve_coding"), reg, budget=Budget(10, max_cost_units=6.0),
                           cost_estimates=costs)
        self.assertEqual(trace.budget, Budget(10, 6.0))
        # stable capability_id order: teacher.* (2 units) is allocated before training.* (5 units)
        self.assertEqual(trace.entry("teacher.datagen.distilabel").outcome, Outcome.RUNNABLE)
        e = trace.entry("training.sft.axolotl")
        self.assertEqual((e.outcome, e.reason), (Outcome.BLOCKED, Reason.INSUFFICIENT_BUDGET))
        self.assertEqual(e.estimated_cost, 5.0)
        self.assertIn("remaining 4", e.details[0])

    def test_zero_budget_blocks_everything_eligible(self):
        trace = full_route(objective("evaluate", budget=Budget(0)), fixture_registry())
        self.assertEqual(trace.runnable(), ())
        self.assertEqual(trace.summary()["blocked"], 4)

    def test_unknown_resource_estimate(self):
        trace = full_route(objective("improve_coding"), fixture_registry(), cost_estimates={})
        self.assertEqual(trace.entry("training.sft.trl_peft").reason, Reason.UNKNOWN_RESOURCE_ESTIMATE)
        with self.assertRaises(InvariantViolation):
            full_route(objective("improve_coding"), fixture_registry(), cost_estimates={"x": -1})

    def test_license_blocked_precedes_execution_disabled(self):
        reg = fixture_registry(approve=False, enable=False)
        trace = full_route(objective("improve_coding"), reg)
        e = trace.entry("training.sft.trl_peft")
        self.assertEqual((e.outcome, e.reason), (Outcome.BLOCKED, Reason.LICENSE_BLOCKED))
        self.assertTrue(any(d.startswith("execution_disabled") for d in e.details))
        self.assert_all_explained(trace, reg)

    def test_not_matching_objective_is_skipped(self):
        trace = full_route(objective("improve_style"), fixture_registry())
        self.assertEqual([e.capability_id for e in trace.runnable()], ["behavior.style.repeng"])
        self.assertEqual(trace.entry("search.optuna").reason, Reason.NOT_MATCHING_OBJECTIVE)


class S04_T06_ProvidersAndAliases(unittest.TestCase):
    """[S04-T06] alias providers, one library serving several zones, duplicate vs distinct methods."""

    def test_alias_providers_resolve_to_canonical_repo(self):
        pc = ProviderCatalog.from_catalog_document(catalog_doc(False))
        for alias in ("hiyouga/LLaMA-Factory", "https://github.com/hiyouga/LLaMA-Factory.git", "LlamaFactory",
                      "HIYOUGA__LLAMAFACTORY"):
            self.assertEqual(pc.resolve(alias).repo_id, "hiyouga__llamafactory", alias)
        self.assertEqual(pc.resolve("volcengine/verl").repo_id, "verl-project__verl")
        self.assertEqual(pc.resolve("TRL").repo_id, "huggingface__trl")
        with self.assertRaises(PolicyViolation):
            pc.resolve("someone/unknown-lib")

    def test_registry_canonicalizes_alias_and_rejects_double_alias(self):
        reg = fixture_registry([])
        stored = reg.register(Capability.from_dict(cap_dict(provider_repo_ids=["huggingface/trl", "PEFT"])))
        self.assertEqual(stored.provider_repo_ids, ("huggingface__peft", "huggingface__trl"))
        with self.assertRaises(InvariantViolation):
            reg.register(Capability.from_dict(cap_dict(capability_id="training.sft.dup",
                                                       provider_repo_ids=["huggingface/trl", "TRL"])))
        with self.assertRaises(InvariantViolation):
            reg.register(Capability.from_dict(cap_dict()))  # duplicate capability_id

    def test_alias_providers_with_same_equivalence_class_are_duplicates(self):
        caps = [cap_dict(capability_id="training.sft.a", provider_repo_ids=["huggingface__trl"]),
                cap_dict(capability_id="training.sft.b", implementation_id="trl@fixture",
                         provider_repo_ids=["https://github.com/huggingface/trl.git"])]
        reg = fixture_registry(caps)
        self.assertEqual(reg.providers(), {"huggingface__trl": ("training.sft.a", "training.sft.b")})
        trace = full_route(objective("improve_coding"), reg)
        self.assertEqual([e.capability_id for e in trace.runnable()], ["training.sft.a"])
        self.assertEqual(trace.entry("training.sft.b").duplicate_of, "training.sft.a")

    def test_one_library_serves_multiple_zones(self):
        reg = load_registry(ROOT)
        peft = reg.providers()["huggingface__peft"]
        self.assertEqual(peft, ("merge.adapter.peft", "training.preference.trl_peft", "training.sft.trl_peft"))
        self.assertEqual({reg.get(c).zone for c in peft}, {"code_tool", "fusion", "truthfulness"})
        self.assertEqual(len(reg.providers()["arcee-ai__mergekit"]), 4)

    def test_distinct_methods_same_library_all_runnable(self):
        trace = full_route(objective("merge_compatible"), fixture_registry())
        self.assertEqual([e.capability_id for e in trace.runnable()],
                         ["merge.adapter.peft", "merge.dare.mergekit", "merge.linear.mergekit",
                          "merge.slerp.mergekit", "merge.ties.mergekit"])

    def test_matching_labels_do_not_imply_equivalence(self):
        caps = [cap_dict(capability_id="training.sft.v1", equivalence_class="training.sft.lora_v1"),
                cap_dict(capability_id="training.sft.v2", equivalence_class="training.sft.lora_v2",
                         implementation_id="trl-peft@other_digest")]
        trace = full_route(objective("improve_coding"), fixture_registry(caps))
        self.assertEqual(len(trace.runnable()), 2)


if __name__ == "__main__":
    unittest.main()
