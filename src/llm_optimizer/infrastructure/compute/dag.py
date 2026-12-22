"""DAG manifests: deterministic, content-addressed serialization of a planned DAG (stage S05)."""

from __future__ import annotations

from typing import Any, Mapping

from ...domain.canonical import digest_of
from ...domain.dag import Dag, DagNode

DAG_MANIFEST_VERSION = 1


def dag_manifest(dag: Dag) -> dict[str, Any]:
    """Nodes in topological order with their semantic keys. Identical DAGs give identical manifests."""
    return {
        "schema_version": DAG_MANIFEST_VERSION,
        "order": list(dag.order),
        "nodes": [dict(dag.nodes[nid].to_dict(), semantic_key=dag.keys[nid]) for nid in dag.order],
    }


def manifest_digest(dag: Dag) -> str:
    return digest_of(dag_manifest(dag))


def dag_from_manifest(manifest: Mapping[str, Any]) -> Dag:
    if manifest.get("schema_version") != DAG_MANIFEST_VERSION:
        raise ValueError("unsupported DAG manifest version")
    nodes = []
    for d in manifest["nodes"]:
        d = dict(d)
        recorded = d.pop("semantic_key", None)
        nodes.append((DagNode.from_dict(d), recorded))
    dag = Dag(n for n, _ in nodes)
    for n, recorded in nodes:
        if recorded is not None and dag.keys[n.node_id] != recorded:
            raise ValueError(f"semantic key mismatch for {n.node_id}: manifest {recorded} != computed {dag.keys[n.node_id]}")
    return dag
