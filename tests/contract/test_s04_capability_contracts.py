"""S04 contract tests: shipped capability contracts, schemas and route evidence.

Test IDs are mapped in configs/requirements/traceability.json ("s04_tests").
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tests._support import ROOT, load_json

from llm_optimizer.application.route import JsonCapabilitySource, Outcome, Reason, load_registry, route
from llm_optimizer.domain.capability import EvidenceStatus, ExecutionStatus
from llm_optimizer.domain.errors import InvariantViolation, PolicyViolation
from llm_optimizer.domain.objective import Budget, Goal, ObjectiveSpec, RouteMode
from llm_optimizer.infrastructure.schema_validation import load_schema, validate
from tests.unit.test_s04_router import ALL_PROFILES, ALL_TRAITS, fixture_registry

SCHEMAS = ROOT / "schemas"
CAP_DIR = ROOT / "configs" / "capabilities"
EXPECTED_CAPABILITIES = {
    "training.sft.trl_peft", "training.preference.trl_peft", "training.sft.unsloth", "training.sft.axolotl",
    "training.sft.llamafactory", "merge.linear.mergekit", "merge.slerp.mergekit", "merge.ties.mergekit",
    "merge.dare.mergekit", "merge.adapter.peft", "eval.code.evalplus", "eval.general.lm_eval",
    "eval.agent.inspect_ai", "eval.code.livecodebench", "teacher.datagen.distilabel", "inference.paged_kv.vllm",
    "behavior.style.repeng", "search.optuna",
}


def obj(*goals, mode=RouteMode.DEFAULT, safety=None):
    return ObjectiveSpec(goals=goals, dataset_ids=("ds",), policy_id="quality-safety-v1", budget=Budget(50),
                         evaluation_protocol_id="eval-protocol", mode=mode, safety_evaluation_protocol_id=safety)


class S04_T03_CapabilityInventory(unittest.TestCase):
    """[S04-T03] shipped capability contracts validate, reference catalog providers and claim no verification."""

    def test_every_file_validates_against_schema(self):
        schema = load_schema(SCHEMAS, "capability")
        files = sorted(CAP_DIR.glob("*.json"))
        self.assertEqual({p.stem for p in files}, EXPECTED_CAPABILITIES)
        for p in files:
            doc = json.loads(p.read_text())
            self.assertEqual(validate(doc, schema), [], p.name)
            for key in ("equivalence_class", "provider_repo_ids", "zone"):
                self.assertIn(key, doc, p.name)

    def test_nothing_is_verified_or_enabled(self):
        reg = load_registry(ROOT)
        self.assertEqual(len(reg), len(EXPECTED_CAPABILITIES))
        for c in reg.capabilities():
            self.assertIs(c.evidence_status, EvidenceStatus.PROPOSED, c.capability_id)
            self.assertIs(c.execution_status, ExecutionStatus.DISABLED_UNTIL_VERIFIED, c.capability_id)
            self.assertTrue(c.source_digest.startswith("unpinned"), "no pinned source digest exists before S01")

    def test_providers_are_preferred_or_research_catalog_entries(self):
        doc = load_json("manifests/repositories/catalog.json")
        tracks = {r["repo_id"]: r["track"] for r in doc["repositories"]}
        for c in load_registry(ROOT).capabilities():
            for r in c.provider_repo_ids:
                self.assertIn(tracks[r], {"preferred", "research"}, (c.capability_id, r))

    def test_sft_implementations_share_one_equivalence_class(self):
        classes = load_registry(ROOT).equivalence_classes()
        self.assertEqual(classes["training.sft.lora"], ("training.sft.axolotl", "training.sft.llamafactory",
                                                         "training.sft.trl_peft", "training.sft.unsloth"))
        merge = [k for k in classes if k.startswith("merge.")]
        self.assertEqual(len(merge), 5, "each merge method is a distinct equivalence class")

    def test_preference_contract_matches_spec_example(self):
        c = load_registry(ROOT).get("training.preference.trl_peft")
        self.assertIn("reduce_incorrect_agreement", c.allowed_objectives)
        self.assertEqual((c.output_kind, c.input_kind, c.requires_training), ("adapter", ("dataset", "model"), True))
        self.assertIn("verified_base_lineage", c.supported_model_constraints)

    def test_behavior_contract_is_style_only(self):
        c = load_registry(ROOT).get("behavior.style.repeng")
        self.assertEqual(c.allowed_objectives, ("improve_style",))
        self.assertEqual(c.output_kind, "control_vector")

    def test_loader_rejects_bad_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shutil.copy(CAP_DIR / "merge.linear.mergekit.json", d / "wrong_name.json")
            with self.assertRaises(InvariantViolation):
                load_registry(ROOT, d)
            (d / "wrong_name.json").unlink()
            doc = json.loads((CAP_DIR / "merge.linear.mergekit.json").read_text())
            doc["unknown_field"] = 1
            (d / "merge.linear.mergekit.json").write_text(json.dumps(doc))
            with self.assertRaises(InvariantViolation):
                load_registry(ROOT, d)
            doc.pop("unknown_field")
            doc["provider_repo_ids"] = ["p-e-w__heretic"]
            (d / "merge.linear.mergekit.json").write_text(json.dumps(doc))
            with self.assertRaises(PolicyViolation):
                load_registry(ROOT, d)
            doc["provider_repo_ids"] = ["arcee-ai__mergekit"]
            doc["execution_status"] = "enabled"
            doc["evidence_status"] = "VERIFIED"
            (d / "merge.linear.mergekit.json").write_text(json.dumps(doc))
            with self.assertRaises(PolicyViolation, msg="license pending in catalog"):
                load_registry(ROOT, d)
            (d / "merge.linear.mergekit.json").write_text("{not json")
            with self.assertRaises(InvariantViolation):
                JsonCapabilitySource(d, load_schema(SCHEMAS, "capability")).load()

    def test_spec_capability_example_still_validates(self):
        # Schema change is additive: the S00/spec example without S04 fields still validates.
        cap = {"capability_id": "training.preference.peft", "algorithm_family": "preference_training",
               "implementation_id": "trl-peft@PINNED_SOURCE_DIGEST", "evidence_status": "PROPOSED",
               "allowed_objectives": ["reduce_incorrect_agreement"], "input_kind": ["model", "dataset"],
               "output_kind": "adapter", "runtime_profile_id": "train-profile",
               "supported_model_constraints": ["verified_base_lineage"], "resource_estimator_id": "train-estimator-v1",
               "shared_operation_ids": ["tokenize", "baseline_eval"], "requires_training": True,
               "execution_status": "disabled_until_verified"}
        self.assertEqual(validate(cap, load_schema(SCHEMAS, "capability")), [])


class S04_T07_ShippedConfigRouteEvidence(unittest.TestCase):
    """[S04-T07] with shipped configs nothing is runnable and every capability's outcome is explained."""

    def test_zero_runnable_for_every_goal_even_with_all_profiles(self):
        reg = load_registry(ROOT)
        schema = load_schema(SCHEMAS, "route_trace")
        for g in Goal:
            o = obj(g.value, safety="safety-eval-protocol" if g is Goal.REDUCE_OVERREFUSAL_BENIGN else None)
            for mode in RouteMode:
                o2 = ObjectiveSpec.from_dict({**o.to_dict(), "mode": mode.value})
                trace = route(o2, reg, available_profiles=ALL_PROFILES, model_traits=ALL_TRAITS)
                self.assertEqual(trace.runnable(), (), (g, mode))
                self.assertEqual(validate(trace.to_dict(), schema), [])
                self.assertEqual(len(trace.entries), len(reg))
                for e in trace.entries:
                    self.assertTrue(e.details, e.capability_id)
                    if e.matched_goals:
                        self.assertEqual((e.outcome, e.reason), (Outcome.BLOCKED, Reason.LICENSE_BLOCKED))
                        self.assertTrue(any(d.startswith("execution_disabled") for d in e.details))
                    else:
                        self.assertEqual(e.reason, Reason.NOT_MATCHING_OBJECTIVE)

    def test_objective_documents_validate(self):
        schema = load_schema(SCHEMAS, "objective")
        self.assertEqual(validate(obj("improve_coding", "evaluate").to_dict(), schema), [])
        bad = obj("improve_coding").to_dict()
        bad["goals"] = ["remove_refusals"]
        self.assertNotEqual(validate(bad, schema), [])

    def test_enabled_fixture_trace_validates_and_is_stable(self):
        schema = load_schema(SCHEMAS, "route_trace")
        o = obj("improve_coding", "merge_compatible", "evaluate", "improve_style", "reduce_incorrect_agreement")
        t1 = route(o, fixture_registry(), available_profiles=ALL_PROFILES, model_traits=ALL_TRAITS)
        t2 = route(o, fixture_registry(order_seed=7), available_profiles=ALL_PROFILES, model_traits=ALL_TRAITS)
        self.assertEqual(validate(t1.to_dict(), schema), [])
        self.assertEqual(t1.digest(), t2.digest())
        self.assertTrue(re.fullmatch(r"sha256:[0-9a-f]{64}", t1.digest()))
        self.assertGreater(len(t1.runnable()), 0)


class S04_T08_Traceability(unittest.TestCase):
    """[S04-T08] every S04 test ID is declared, mapped to a requirement and implemented."""

    def test_s04_ids_declared_mapped_implemented(self):
        tr = load_json("configs/requirements/traceability.json")
        declared = set(tr["s04_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S04-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text() for p in (ROOT / "tests").rglob("test_s04_*.py"))
        implemented = set(re.findall(r"\[(S04-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":
    unittest.main()
