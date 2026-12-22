"""Canonical dependency keys and per-class cache contracts (spec section 10 cache table).

Each cache class declares which key components must be present (non-null) so the semantic key
actually changes when a reuse-relevant input changes: e.g. a prepared dataset must name its
tokenizer, template and truncation in ``config``; an evaluation must carry evaluator
implementation, protocol, policy, seed and hardware semantics. Model weights and adapters enter
the key through input digests (``ArtifactRef.digest`` or upstream semantic keys).
"""

from __future__ import annotations

from typing import Mapping

from ...domain.dag import Dag, DagNode
from ...domain.errors import InvariantViolation
from ...domain.job import CacheClass, SemanticKeyFields

# class -> (required non-null key fields, required config keys, minimum number of input digests)
CLASS_CONTRACTS: Mapping[CacheClass, tuple[tuple[str, ...], tuple[str, ...], int]] = {
    CacheClass.MODEL_ARTIFACT: (("implementation", "runtime"), (), 1),
    CacheClass.PREPARED_DATASET: (("implementation",), ("tokenizer", "template", "truncation", "split"), 1),
    CacheClass.TEACHER_OUTPUTS: (("implementation", "authorization_scope"), ("provider", "model", "prompt", "decoding"), 0),
    CacheClass.ACTIVATIONS: (("runtime",), ("precision", "layers"), 1),
    CacheClass.KV_PREFIX: (("runtime", "authorization_scope"), ("token_prefix_digest",), 1),
    CacheClass.EVALUATION: (("implementation", "evaluation_protocol", "policy", "seed", "hardware_semantics",
                             "authorization_scope"), ("benchmark", "decoding"), 1),
    CacheClass.DELTA: (("implementation",), ("representation", "conversion_spec"), 2),
    CacheClass.OPERATIONAL: ((), (), 0),
}


def node_semantic_fields(dag: Dag, node_id: str) -> SemanticKeyFields:
    """The exact eleven key fields hashed for ``node_id`` (for audit/evidence)."""
    node = dag.nodes[node_id]
    return node.key_fields(dag.keys[u] for u in node.upstream)


def contract_violations(node: DagNode) -> list[str]:
    fields, config_keys, min_inputs = CLASS_CONTRACTS[node.cache_class]
    problems = [f"{node.node_id}: {node.cache_class.value} requires non-null '{f}'"
                for f in fields if getattr(node, f) is None]
    cfg = node.config if isinstance(node.config, Mapping) else {}
    problems += [f"{node.node_id}: {node.cache_class.value} requires config key '{k}'"
                 for k in config_keys if k not in cfg]
    if len(node.inputs) + len(node.upstream) < min_inputs:
        problems.append(f"{node.node_id}: {node.cache_class.value} requires >= {min_inputs} input digest(s)")
    return problems


def check_class_contracts(dag: Dag) -> None:
    problems = [p for n in dag for p in contract_violations(n)]
    if problems:
        raise InvariantViolation("cache class contract violations: " + "; ".join(problems))
