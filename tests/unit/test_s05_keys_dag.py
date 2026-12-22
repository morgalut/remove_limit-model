"""S05 unit tests: semantic keys, DAG validation, reuse policy and cache scope.

Test IDs are mapped in configs/requirements/traceability.json ("s05_tests").
"""

from __future__ import annotations

import json
import re
import unittest

from tests._support import ROOT

from llm_optimizer.domain.artifacts import ArtifactRef
from llm_optimizer.domain.dag import Dag, DagNode, DagValidationError, OutputSpec
from llm_optimizer.domain.errors import InvariantViolation
from llm_optimizer.domain.job import (
    SEMANTIC_KEY_FIELDS,
    CacheClass,
    CacheScope,
    Determinism,
    ReusePolicy,
    SemanticKeyFields,
    freeze_json,
    reuse_decision,
    scope_may_read,
    semantic_key,
)
from llm_optimizer.infrastructure.compute.dag import dag_from_manifest, dag_manifest, manifest_digest

D1 = "sha256:" + "1" * 64
D2 = "sha256:" + "2" * 64

BASE_FIELDS = {
    "operation": "train.sft",
    "implementation": "trl_peft@abc1234",
    "runtime": "linux-x86_64-py312-cpu",
    "inputs": (D1,),
    "config": {"lr": 0.0002, "epochs": 3},
    "schema": 1,
    "seed": 17,
    "policy": "quality-safety-v1",
    "evaluation_protocol": None,
    "authorization_scope": None,
    "hardware_semantics": {"gpu": None},
}


def ref(digest: str = D1, kind: str = "model") -> ArtifactRef:
    return ArtifactRef(id="art-" + digest.split(":")[1][:32], digest=digest, kind=kind)


def node(node_id: str, **kw) -> DagNode:
    params = dict(operation="train.sft", cache_class=CacheClass.MODEL_ARTIFACT,
                  outputs=(OutputSpec(name="out", kind="model"),), inputs=(ref(),))
    params.update(kw)
    return DagNode(node_id=node_id, **params)


class S05_T01_SemanticKey(unittest.TestCase):
    """[S05-T01] The semantic key is the canonical digest of exactly eleven required fields."""

    def test_key_is_deterministic(self) -> None:
        a = semantic_key(**BASE_FIELDS)
        b = semantic_key(**dict(reversed(list(BASE_FIELDS.items()))))
        self.assertEqual(a, b, "key must not depend on keyword order")
        self.assertRegex(a, r"^sha256:[0-9a-f]{64}$")
        self.assertEqual(a, SemanticKeyFields(**BASE_FIELDS).key())

    def test_every_field_changes_the_key(self) -> None:
        """A change in any one of the eleven fields must invalidate the cache entry."""
        base = semantic_key(**BASE_FIELDS)
        changes = {
            "operation": "train.dpo",
            "implementation": "trl_peft@def5678",      # pinned commit changed
            "runtime": "linux-x86_64-py312-cu124",      # runtime/driver changed
            "inputs": (D2,),                            # different model weights
            "config": {"lr": 0.0003, "epochs": 3},      # hyper-parameter changed
            "schema": 2,
            "seed": 18,
            "policy": "quality-safety-v2",              # policy changed
            "evaluation_protocol": "humaneval-plus-v1",
            "authorization_scope": "holdout",           # access scope changed
            "hardware_semantics": {"gpu": "a100"},
        }
        self.assertEqual(set(changes), set(SEMANTIC_KEY_FIELDS), "every key field must be exercised")
        seen = {base}
        for field, value in changes.items():
            with self.subTest(field=field):
                k = semantic_key(**{**BASE_FIELDS, field: value})
                self.assertNotEqual(k, base, f"changing {field} must change the key")
                self.assertNotIn(k, seen, f"changing {field} collides with another variant")
                seen.add(k)

    def test_input_order_matters(self) -> None:
        a = semantic_key(**{**BASE_FIELDS, "inputs": (D1, D2)})
        b = semantic_key(**{**BASE_FIELDS, "inputs": (D2, D1)})
        self.assertNotEqual(a, b, "inputs are an ordered sequence")

    def test_missing_or_unknown_fields_are_errors(self) -> None:
        incomplete = {k: v for k, v in BASE_FIELDS.items() if k != "seed"}
        with self.assertRaises(InvariantViolation) as cm:
            semantic_key(**incomplete)
        self.assertIn("missing", str(cm.exception))
        with self.assertRaises(InvariantViolation):
            semantic_key(**{**BASE_FIELDS, "extra_field": 1})

    def test_null_is_an_explicit_value(self) -> None:
        with_null = semantic_key(**{**BASE_FIELDS, "implementation": None})
        self.assertNotEqual(with_null, semantic_key(**BASE_FIELDS))

    def test_inputs_must_be_digests(self) -> None:
        with self.assertRaises(InvariantViolation):
            semantic_key(**{**BASE_FIELDS, "inputs": ("not-a-digest",)})
        with self.assertRaises(InvariantViolation):
            semantic_key(**{**BASE_FIELDS, "inputs": D1})  # a bare string is not a sequence of digests

    def test_config_is_frozen_and_json_only(self) -> None:
        fields = SemanticKeyFields(**BASE_FIELDS)
        with self.assertRaises(TypeError):
            fields.config["lr"] = 1  # type: ignore[index]
        with self.assertRaises(TypeError):
            freeze_json({"bad": object()})
        self.assertEqual(json.loads(json.dumps(fields.to_dict()))["config"], {"lr": 0.0002, "epochs": 3})

    def test_round_trip_through_mapping(self) -> None:
        fields = SemanticKeyFields(**BASE_FIELDS)
        self.assertEqual(SemanticKeyFields.from_mapping(fields.to_dict()).key(), fields.key())


class S05_T01_ReusePolicy(unittest.TestCase):
    """[S05-T01] Stochastic results are only reusable with a fixed seed and a documented policy."""

    def test_reuse_matrix(self) -> None:
        cases = [
            (Determinism.DETERMINISTIC, None, ReusePolicy(), True, "deterministic"),
            (Determinism.STOCHASTIC, None, ReusePolicy(), False, "stochastic_without_fixed_seed"),
            (Determinism.STOCHASTIC, 7, ReusePolicy(), False, "stochastic_without_reuse_policy"),
            (Determinism.STOCHASTIC, 7, ReusePolicy(True, "sampling is seeded and audited"), True,
             "stochastic_with_fixed_seed_and_reuse_policy"),
        ]
        for determinism, seed, policy, expected, reason in cases:
            with self.subTest(determinism=determinism, seed=seed):
                self.assertEqual(reuse_decision(determinism, seed, policy), (expected, reason))

    def test_stochastic_reuse_requires_a_rationale(self) -> None:
        with self.assertRaises(InvariantViolation):
            ReusePolicy(allow_stochastic_reuse=True)
        with self.assertRaises(InvariantViolation):
            ReusePolicy(allow_stochastic_reuse=True, rationale="   ")


class S05_T04_CacheScope(unittest.TestCase):
    """[S05-T04] Evaluator-private (holdout) results are never readable by the optimizer."""

    def test_scope_read_matrix(self) -> None:
        self.assertTrue(scope_may_read(CacheScope.OPTIMIZER, CacheScope.OPTIMIZER))
        self.assertTrue(scope_may_read(CacheScope.OPTIMIZER, CacheScope.EVALUATOR))
        self.assertTrue(scope_may_read(CacheScope.EVALUATOR, CacheScope.EVALUATOR))
        self.assertFalse(scope_may_read(CacheScope.EVALUATOR, CacheScope.OPTIMIZER),
                         "the optimizer must never read evaluator-private results")
        self.assertTrue(CacheScope.EVALUATOR.private)
        self.assertFalse(CacheScope.OPTIMIZER.private)

    def test_authorization_scope_is_part_of_the_key(self) -> None:
        dev = semantic_key(**{**BASE_FIELDS, "authorization_scope": "dev"})
        holdout = semantic_key(**{**BASE_FIELDS, "authorization_scope": "holdout"})
        self.assertNotEqual(dev, holdout, "a dev result can never be served as a holdout result")


class S05_T01_DagValidation(unittest.TestCase):
    """[S05-T01] The DAG validates structure and orders nodes deterministically."""

    def test_topological_order_is_deterministic(self) -> None:
        nodes = [node("a"), node("b", upstream=("a",)), node("c", upstream=("a",)),
                 node("d", upstream=("b", "c"))]
        first = Dag(nodes).order
        for permutation in ([3, 2, 1, 0], [1, 3, 0, 2], [2, 0, 3, 1]):
            with self.subTest(permutation=permutation):
                self.assertEqual(Dag([nodes[i] for i in permutation]).order, first,
                                 "order must not depend on construction order")
        self.assertEqual(first, ("a", "b", "c", "d"))

    def test_cycle_is_reported_with_its_path(self) -> None:
        with self.assertRaises(DagValidationError) as cm:
            Dag([node("a", upstream=("c",)), node("b", upstream=("a",)), node("c", upstream=("b",))])
        message = str(cm.exception)
        self.assertIn("cycle", message.lower())
        self.assertTrue(re.search(r"a|b|c", message), "the offending path must be named")

    def test_self_dependency_and_unknown_upstream_are_rejected(self) -> None:
        with self.assertRaises(DagValidationError):
            node("a", upstream=("a",))
        with self.assertRaises(DagValidationError):
            Dag([node("a", upstream=("ghost",))])

    def test_duplicate_node_ids_are_rejected(self) -> None:
        with self.assertRaises(DagValidationError):
            Dag([node("a"), node("a")])

    def test_nodes_require_typed_outputs_and_valid_ids(self) -> None:
        with self.assertRaises(InvariantViolation):
            node("a", outputs=())
        with self.assertRaises(InvariantViolation):
            node("Bad Id")
        with self.assertRaises(InvariantViolation):
            node("a", outputs=(OutputSpec(name="o", kind="not-a-kind"),))
        with self.assertRaises(InvariantViolation):
            node("a", cache_class=CacheClass.EVALUATION)  # evaluation requires a protocol

    def test_node_is_immutable(self) -> None:
        n = node("a")
        with self.assertRaises(Exception):
            n.operation = "other"  # type: ignore[misc]

    def test_shared_ancestor_is_deduplicated(self) -> None:
        """Two identical preparation nodes collapse to one, so the ancestor executes once."""
        shared_a = node("prep.a", operation="data.prepare")
        shared_b = node("prep.b", operation="data.prepare")
        # The two consumers differ (different hyper-parameters), so only the ancestor may collapse.
        dag = Dag([shared_a, shared_b,
                   node("train.x", upstream=("prep.a",), config={"lr": 1e-4}),
                   node("train.y", upstream=("prep.b",), config={"lr": 3e-4})])
        self.assertEqual(dag.semantic_key("prep.a"), dag.semantic_key("prep.b"))
        result = dag.dedup()
        self.assertEqual(result.requested_nodes, 4)
        self.assertEqual(result.unique_nodes, 3, "the duplicate ancestor is suppressed")
        self.assertEqual(dict(result.aliases), {"prep.b": "prep.a"})
        self.assertEqual(result.dag.nodes["train.y"].upstream, ("prep.a",),
                         "dependants are rewired to the canonical node")
        for nid in result.dag.order:
            self.assertEqual(result.dag.semantic_key(nid), dag.semantic_key(nid),
                             "dedup must not change any semantic key")

    def test_identical_subgraphs_collapse_entirely(self) -> None:
        """Two identical pipelines are one pipeline: the whole duplicated branch is suppressed."""
        dag = Dag([node("prep.a", operation="data.prepare"), node("prep.b", operation="data.prepare"),
                   node("train.x", upstream=("prep.a",)), node("train.y", upstream=("prep.b",))])
        result = dag.dedup()
        self.assertEqual((result.requested_nodes, result.unique_nodes), (4, 2))
        self.assertEqual(dict(result.aliases), {"prep.b": "prep.a", "train.y": "train.x"})

    def test_non_reusable_nodes_are_never_merged(self) -> None:
        a = node("s.a", determinism=Determinism.STOCHASTIC, seed=None)
        b = node("s.b", determinism=Determinism.STOCHASTIC, seed=None)
        dag = Dag([a, b])
        self.assertEqual(dag.semantic_key("s.a"), dag.semantic_key("s.b"))
        self.assertFalse(dag.nodes["s.a"].reusable)
        self.assertEqual(dag.nodes["s.a"].reuse_reason, "stochastic_without_fixed_seed")
        self.assertEqual(dag.dedup().unique_nodes, 2, "stochastic work without a seed must run twice")

    def test_downstream_key_depends_on_upstream_key(self) -> None:
        dag1 = Dag([node("a"), node("b", upstream=("a",))])
        dag2 = Dag([node("a", config={"changed": True}), node("b", upstream=("a",))])
        self.assertNotEqual(dag1.semantic_key("b"), dag2.semantic_key("b"),
                            "a changed ancestor must invalidate everything downstream")

    def test_manifest_round_trip_is_stable(self) -> None:
        dag = Dag([node("a"), node("b", upstream=("a",))])
        manifest = dag_manifest(dag)
        restored = dag_from_manifest(json.loads(json.dumps(manifest)))
        self.assertEqual(restored.order, dag.order)
        self.assertEqual(dict(restored.keys), dict(dag.keys))
        self.assertEqual(manifest_digest(restored), manifest_digest(dag))


class S05_T07_Traceability(unittest.TestCase):
    """[S05-T07] every S05 test ID is declared, mapped to a requirement and implemented."""

    def test_s05_ids_declared_mapped_implemented(self) -> None:
        tr = json.loads((ROOT / "configs/requirements/traceability.json").read_text(encoding="utf-8"))
        declared = set(tr["s05_tests"])
        mapped = {t for r in tr["requirements"] for t in r["test_ids"] if t.startswith("S05-")}
        self.assertEqual(mapped, declared)
        source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").rglob("test_*.py"))
        implemented = set(re.findall(r"\[(S05-T\d{2})\]", source))
        self.assertEqual(declared, implemented)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
