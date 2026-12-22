"""Report rendering for stage S12: turn the evidence that exists into one validated document.

The document is validated against ``schemas/report.json`` before it is returned, so a report can
never be shipped with a section missing. Sections whose evidence does not exist locally are
rendered as ``{"status": "absent", "reason": "<why>"}`` — never omitted, never empty-but-present,
because an absent measurement must not read like a passing one.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

from .. import SPEC_REVISION, __version__
from ..domain.artifacts import GateStatus
from ..domain.errors import InvariantViolation
from ..domain.gate import GateDecision, MetricDecision
from ..domain.model_artifact import ModelArtifact
from ..infrastructure.schema_validation import load_schema, validate
from .exit_reasons import CliError, ExitReason, exit_reason_table

REPORT_SCHEMA_VERSION = 1
MAX_AUDIT_LINKS = 50


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def absent(reason: str, **fields: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"status": "absent", "reason": reason}
    out.update(fields)
    return out


def present(**fields: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"status": "present", "reason": None}
    out.update(fields)
    return out


# --------------------------------------------------------------------------- gate decisions


_METRIC_FIELDS = (
    "metric_id", "slice", "capability", "kind", "critical", "status", "reason", "n_tasks", "n_units",
    "baseline_mean", "candidate_mean", "statistic", "point", "ci_low", "ci_high", "threshold",
    "p_value", "p_holm")


def gate_decision_from_dict(doc: Mapping[str, Any]) -> GateDecision:
    """Rebuild a :class:`GateDecision` from ``GateDecision.to_dict()``.

    The domain invariants run again here, so a hand-edited "PASS" that carries reject reasons,
    sets ``promotion_allowed`` or clears ``approval_required`` is refused rather than honoured.
    The rebuilt decision's digest equals the original's, which is what binds an approval to it.
    """
    missing = [k for k in ("status", "stage", "candidate_id", "baseline_id", "evaluator_id",
                           "policy_id", "policy_digest", "metric_decisions") if k not in doc]
    if missing:
        raise CliError(ExitReason.INVALID_CONFIG,
                       f"gate decision is missing required fields: {missing}",
                       remedy="supply the JSON written by evaluation.gates.decide(...).to_dict()")
    metrics = []
    for raw in doc["metric_decisions"]:
        unknown = sorted(set(raw) - set(_METRIC_FIELDS))
        if unknown:
            raise CliError(ExitReason.INVALID_CONFIG, f"metric decision has unknown fields {unknown}")
        try:
            metrics.append(MetricDecision(**{k: raw[k] for k in _METRIC_FIELDS if k in raw}))
        except TypeError as exc:
            raise CliError(ExitReason.INVALID_CONFIG, f"metric decision is malformed: {exc}") from exc
    try:
        return GateDecision(
            status=GateStatus(doc["status"]), stage=doc["stage"], candidate_id=doc["candidate_id"],
            baseline_id=doc["baseline_id"], evaluator_id=doc["evaluator_id"],
            policy_id=doc["policy_id"], policy_digest=doc["policy_digest"],
            protocol_digest=doc.get("protocol_digest"), dataset_digest=doc.get("dataset_digest"),
            metric_decisions=tuple(metrics), reasons=tuple(doc.get("reasons", ())),
            reject_reasons=tuple(doc.get("reject_reasons", ())),
            bootstrap=dict(doc.get("bootstrap", {})),
            approval_required=bool(doc.get("approval_required", True)),
            promotion_allowed=bool(doc.get("promotion_allowed", False)),
        )
    except (InvariantViolation, ValueError, TypeError) as exc:
        # A document that violates a gate invariant is not a gate decision. It is refused here
        # rather than allowed to surface as a traceback, so a forged "PASS" can never be rendered
        # or promoted against.
        raise CliError(ExitReason.INVALID_CONFIG,
                       f"this document is not a valid gate decision: {exc}",
                       remedy="supply the JSON written by evaluation.gates.decide(...).to_dict(); "
                              "a decision may not claim PASS with reject reasons or failing "
                              "metrics, allow promotion by itself, or waive approval") from exc


def _evaluation_entry(source: str, decision: GateDecision) -> dict[str, Any]:
    d = decision.to_dict()
    return {
        "source": source,
        "gate_status": d["status"],
        "candidate_id": d["candidate_id"],
        "baseline_id": d["baseline_id"],
        "policy_id": d["policy_id"],
        "policy_digest": d["policy_digest"],
        "decision_digest": decision.digest,
        "reasons": list(d["reasons"]),
        "reject_reasons": list(d["reject_reasons"]),
        "metric_decisions": [
            {"metric_id": m["metric_id"], "slice": m["slice"], "status": m["status"],
             "reason": m["reason"], "critical": m["critical"], "point": m["point"],
             "ci_low": m["ci_low"], "ci_high": m["ci_high"], "threshold": m["threshold"]}
            for m in d["metric_decisions"]],
        "promotion_allowed": False,
        "approval_required": True,
    }


def evaluation_section(decisions: Mapping[str, GateDecision]) -> dict[str, Any]:
    if not decisions:
        return absent(
            "no gate decision has been recorded for this subject; nothing has been evaluated locally",
            decisions=[])
    return present(decisions=[_evaluation_entry(src, dec) for src, dec in sorted(decisions.items())])


# --------------------------------------------------------------------------- lineage


def _artifact_row(a: ModelArtifact) -> dict[str, Any]:
    return {"artifact_id": a.id, "digest": a.digest, "kind": a.kind, "name": a.name,
            "base_id": a.base_id, "parent_ids": list(a.parent_ids), "license_id": a.license_id,
            "size_bytes": a.size_bytes, "file_count": a.file_count, "is_original": a.is_original}


def lineage_section(chain: list[ModelArtifact], *, integrity: dict[str, Any] | None = None,
                    reason: str | None = None) -> dict[str, Any]:
    if not chain:
        return absent(reason or "no artifact is registered locally, so there is no lineage to show",
                      chain=[], originals=[],
                      integrity={"checked": False, "verified": None, "problems": []})
    return present(
        chain=[_artifact_row(a) for a in chain],
        originals=[a.id for a in chain if a.is_original],
        integrity=integrity or {"checked": False, "verified": None,
                                "problems": ["integrity was not re-verified for this report"]},
    )


# --------------------------------------------------------------------------- skipped / blocked


def skipped_section(trace: Mapping[str, Any] | None, *, reason: str | None = None) -> dict[str, Any]:
    empty = {"runnable": 0, "skipped": 0, "blocked": 0, "rejected": 0}
    if trace is None:
        return absent(reason or "no route trace is available; run `llmopt plan` to produce one",
                      summary=empty, entries=[])
    summary = dict(empty)
    summary.update({k: v for k, v in trace.get("summary", {}).items() if k in empty})
    return present(
        objective_digest=trace.get("objective_digest"),
        registry_digest=trace.get("registry_digest"),
        mode=trace.get("mode"),
        summary=summary,
        entries=[{"capability_id": e["capability_id"], "implementation_id": e.get("implementation_id", ""),
                  "outcome": e["outcome"], "reason": e["reason"], "details": list(e.get("details", ())),
                  "duplicate_of": e.get("duplicate_of")}
                 for e in trace.get("entries", ())],
    )


# --------------------------------------------------------------------------- resources


def resources_section(host: Mapping[str, Any], usage: Mapping[str, Any] | None,
                      peaks: Mapping[str, Any] | None = None) -> dict[str, Any]:
    host_block = {
        "profile_id": host["profile"]["profile_id"],
        "cpu_count": host.get("cpu_count"),
        "gpu_detected": bool(host["gpu"]["gpu_detected"]),
        "gpu_evidence": dict(host["gpu"]),
        "kernel": str(host.get("kernel", "")),
    }
    if usage is None:
        return absent(
            "no resource ledger exists for this installation; only the observed host is reported "
            "(no device memory figure is claimed without a lease record)",
            host=host_block, devices=[], active_lease_count=None, peaks=dict(peaks or {}))
    return present(host=host_block, devices=[dict(d) for d in usage.get("devices", ())],
                   active_lease_count=usage.get("active_lease_count"), peaks=dict(peaks or {}))


# --------------------------------------------------------------------------- audit


def audit_section(database: str | None, events: list[Any] | None, problems: list[str] | None) -> dict[str, Any]:
    if events is None:
        return absent("no local registry database, so there is no audit chain to link to",
                      database=database, event_count=None, links=[], chain_problems=[])
    links = [{"ref": f"{database}#audit_events/{e.event_id}", "action": e.action,
              "entity_type": e.entity_type, "entity_id": e.entity_id, "ts": e.ts, "actor": e.actor,
              "event_hash": e.event_hash}
             for e in events[-MAX_AUDIT_LINKS:]]
    return present(database=database, event_count=len(events), links=links,
                   chain_problems=list(problems or []))


# --------------------------------------------------------------------------- assembly


def build_report(*, subject: dict[str, Any], lineage: dict[str, Any], skipped: dict[str, Any],
                 evaluation: dict[str, Any], resources: dict[str, Any], audit: dict[str, Any],
                 blocked: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": "optimizer_report",
        "generated_at": utc_now(),
        "offline": True,
        "tool": {"name": "llmopt", "version": __version__, "spec_revision": SPEC_REVISION},
        "subject": subject,
        "lineage": lineage,
        "skipped": skipped,
        "evaluation": evaluation,
        "resources": resources,
        "audit": audit,
        "blocked": list(blocked or []),
        "exit_reason_contract": exit_reason_table(),
    }


def validate_report(document: Mapping[str, Any], schemas_dir: Path) -> list[str]:
    return validate(dict(document), load_schema(Path(schemas_dir), "report"))


def render_text(document: Mapping[str, Any]) -> str:
    """A compact operator view of the same document the JSON carries."""
    lines = [f"optimizer report  ({document['generated_at']}, offline)"]
    subj = document["subject"]
    lines.append(f"  subject: {subj.get('artifact_id') or '(none)'}"
                 f"  pointer={subj.get('pointer') or '(unset)'} generation={subj.get('generation')}")
    for name in ("lineage", "skipped", "evaluation", "resources", "audit"):
        section = document[name]
        head = f"  {name}: {section['status']}"
        if section["status"] == "absent":
            lines.append(f"{head} — {section['reason']}")
            continue
        lines.append(head)
        if name == "lineage":
            for row in section["chain"]:
                mark = "original" if row["is_original"] else f"base={row['base_id']}"
                lines.append(f"      {row['artifact_id']}  {row['kind']}  {mark}")
            lines.append(f"      integrity: checked={section['integrity']['checked']} "
                         f"verified={section['integrity']['verified']} "
                         f"problems={len(section['integrity']['problems'])}")
        elif name == "skipped":
            s = section["summary"]
            lines.append(f"      runnable={s['runnable']} skipped={s['skipped']} "
                         f"blocked={s['blocked']} rejected={s['rejected']}")
            for e in section["entries"]:
                if e["outcome"] != "runnable":
                    detail = e["details"][0] if e["details"] else e["reason"]
                    lines.append(f"      {e['outcome']:<9} {e['capability_id']}: {detail}")
        elif name == "evaluation":
            for d in section["decisions"]:
                lines.append(f"      {d['gate_status']}  {d['candidate_id']} vs {d['baseline_id']} "
                             f"(policy {d['policy_id']}); promotion_allowed=false, approval_required=true")
                for r in d["reject_reasons"]:
                    lines.append(f"        reject: {r}")
        elif name == "resources":
            h = section["host"]
            lines.append(f"      host {h['profile_id']} cpus={h['cpu_count']} gpu_detected={h['gpu_detected']}")
            for d in section["devices"]:
                lines.append(f"      {d['device_id']} {d['kind']}: committed={d['committed_bytes']} "
                             f"free={d['free_bytes']} of {d['total_bytes']}")
        elif name == "audit":
            lines.append(f"      {section['event_count']} events, "
                         f"{len(section['chain_problems'])} chain problems, db={section['database']}")
            for link in section["links"][-5:]:
                lines.append(f"      {link['ref']}  {link['action']}  {link['entity_id']}")
    if document.get("blocked"):
        lines.append("  blocked:")
        for item in document["blocked"]:
            lines.append(f"      {item['item']}: {item['blocked_by']} — {item['detail']}")
            lines.append(f"        next: {item['remedy']}")
    return "\n".join(lines)


def write_report(document: Mapping[str, Any], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
