"""SQLite registry adapter (spec section 13; ADR-004): WAL, foreign keys, single writer.

Every write runs in ``BEGIN IMMEDIATE`` (SQLite then admits exactly one writer at a time across
threads and processes), and every state change inserts its hash-chained ``audit_events`` row and
an ``outbox`` row in the same transaction. One ``SqliteRegistry`` (one connection) per thread.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from ...domain.canonical import canonical_json, digest_of
from ...domain.errors import InvariantViolation, ReasonCode
from ...domain.experiments import Attempt, AttemptState, IllegalTransition, Trial, TrialState, check_transition
from ...domain.model_artifact import ArtifactManifest, DatasetSnapshot, ModelArtifact
from ...domain.registry import (
    ActivePointer,
    Approval,
    ApprovalDecision,
    AuditEvent,
    NotFoundError,
    PointerAction,
    Promotion,
    PromotionRejected,
    StaleGenerationError,
    check_promotion,
    check_restore,
)
from .migrations import MigrationReport, migrate

GENESIS_HASH = "sha256:" + "0" * 64


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def connect(path: Path | str, *, timeout: float = 30.0) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=timeout, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(timeout * 1000)}")
    mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if str(mode).lower() != "wal":
        conn.close()
        raise RuntimeError(f"could not enable WAL (journal_mode={mode})")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA synchronous=FULL")
    return conn


@contextmanager
def write_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Single-writer transaction: BEGIN IMMEDIATE takes the write lock up front."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


class SqliteRegistry:
    """Implements ``ports.registry_store.RegistryStorePort`` (and trial persistence)."""

    def __init__(self, db_path: Path | str, *, migrations_dir: Path | None = None, backup_dir: Path | None = None,
                 timeout: float = 30.0, run_migrations: bool = True) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = connect(self.db_path, timeout=timeout)
        self.migration_report: MigrationReport | None = None
        if run_migrations:
            self.migration_report = migrate(self.conn, self.db_path, migrations_dir=migrations_dir, backup_dir=backup_dir)

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "SqliteRegistry":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ audit
    def _audit(self, actor: str, action: str, entity_type: str, entity_id: str, payload: dict[str, Any]) -> int:
        """Append a hash-chained audit event + outbox row. Must be called inside a write transaction."""
        if not self.conn.in_transaction:
            raise InvariantViolation("audit events must be written inside the change's transaction")
        row = self.conn.execute("SELECT event_hash FROM audit_events ORDER BY event_id DESC LIMIT 1").fetchone()
        prev = row[0] if row else GENESIS_HASH
        body = {"event_uuid": uuid.uuid4().hex, "ts": utc_now(), "actor": actor, "action": action,
                "entity_type": entity_type, "entity_id": entity_id, "payload": payload, "prev_hash": prev}
        event_hash = digest_of(body)
        cur = self.conn.execute(
            "INSERT INTO audit_events(event_uuid, ts, actor, action, entity_type, entity_id, payload_json, prev_hash,"
            " event_hash) VALUES (?,?,?,?,?,?,?,?,?)",
            (body["event_uuid"], body["ts"], actor, action, entity_type, entity_id, canonical_json(payload), prev,
             event_hash))
        event_id = int(cur.lastrowid)
        record = {**body, "event_id": event_id, "event_hash": event_hash}
        self.conn.execute("INSERT INTO outbox(event_id, topic, payload_json, created_at) VALUES (?,?,?,?)",
                          (event_id, action, canonical_json(record), body["ts"]))
        return event_id

    def audit_events(self) -> list[AuditEvent]:
        rows = self.conn.execute("SELECT * FROM audit_events ORDER BY event_id").fetchall()
        return [AuditEvent(event_id=r["event_id"], event_uuid=r["event_uuid"], ts=r["ts"], actor=r["actor"],
                           action=r["action"], entity_type=r["entity_type"], entity_id=r["entity_id"],
                           payload=json.loads(r["payload_json"]), prev_hash=r["prev_hash"],
                           event_hash=r["event_hash"]) for r in rows]

    def verify_audit_chain(self) -> list[str]:
        """Return problems found in the hash chain (empty list means intact)."""
        problems: list[str] = []
        prev = GENESIS_HASH
        for e in self.audit_events():
            body = {"event_uuid": e.event_uuid, "ts": e.ts, "actor": e.actor, "action": e.action,
                    "entity_type": e.entity_type, "entity_id": e.entity_id, "payload": dict(e.payload),
                    "prev_hash": e.prev_hash}
            if e.prev_hash != prev:
                problems.append(f"event {e.event_id}: prev_hash breaks chain")
            if digest_of(body) != e.event_hash:
                problems.append(f"event {e.event_id}: event_hash mismatch")
            prev = e.event_hash
        return problems

    # ------------------------------------------------------------------ artifacts
    def _row_to_artifact(self, r: sqlite3.Row) -> ModelArtifact:
        parents = tuple(x[0] for x in self.conn.execute(
            "SELECT parent_id FROM artifact_edges WHERE child_id=? AND relation='derived_from' ORDER BY rowid",
            (r["artifact_id"],)))
        return ModelArtifact(id=r["artifact_id"], digest=r["digest"], kind=r["kind"], name=r["name"],
                             parent_ids=parents, base_id=r["base_id"], architecture=r["architecture"],
                             dtype=r["dtype"], license_id=r["license_id"], size_bytes=r["size_bytes"],
                             file_count=r["file_count"], metadata=json.loads(r["metadata_json"]))

    def register_artifact(self, artifact: ModelArtifact, manifest: ArtifactManifest, *,
                          actor: str) -> tuple[ModelArtifact, bool]:
        """Insert metadata for an already-published CAS object. Idempotent per digest (first write wins)."""
        if artifact.digest != manifest.digest:
            raise InvariantViolation("artifact digest does not match its manifest")
        if artifact.kind != manifest.kind:
            raise InvariantViolation("artifact kind does not match its manifest")
        if artifact.size_bytes != manifest.total_size or artifact.file_count != len(manifest.files):
            raise InvariantViolation("artifact size/file_count must come from the manifest")
        with write_transaction(self.conn):
            existing = self.conn.execute("SELECT * FROM artifacts WHERE digest=?", (artifact.digest,)).fetchone()
            if existing is not None:
                return self._row_to_artifact(existing), False
            for pid in set(artifact.parent_ids) | ({artifact.base_id} if artifact.base_id else set()):
                if self.conn.execute("SELECT 1 FROM artifacts WHERE artifact_id=?", (pid,)).fetchone() is None:
                    raise NotFoundError(f"lineage reference {pid} is not a registered artifact")
            self.conn.execute(
                "INSERT INTO artifacts(artifact_id, digest, kind, name, base_id, architecture, dtype, license_id,"
                " size_bytes, file_count, manifest_json, metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (artifact.id, artifact.digest, artifact.kind, artifact.name, artifact.base_id, artifact.architecture,
                 artifact.dtype, artifact.license_id, artifact.size_bytes, artifact.file_count,
                 canonical_json(manifest.to_dict()), canonical_json(dict(artifact.metadata)), utc_now()))
            for pid in artifact.parent_ids:
                self.conn.execute("INSERT INTO artifact_edges(child_id, parent_id, relation) VALUES (?,?,?)",
                                  (artifact.id, pid, "derived_from"))
            self._audit(actor, "artifact.registered", "artifact", artifact.id,
                        {"digest": artifact.digest, "kind": artifact.kind, "parent_ids": list(artifact.parent_ids),
                         "base_id": artifact.base_id, "size_bytes": artifact.size_bytes})
        return artifact, True

    def get_artifact(self, artifact_id: str) -> ModelArtifact:
        r = self.conn.execute("SELECT * FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone()
        if r is None:
            raise NotFoundError(f"artifact {artifact_id} not found")
        return self._row_to_artifact(r)

    def get_manifest(self, artifact_id: str) -> ArtifactManifest:
        r = self.conn.execute("SELECT manifest_json FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone()
        if r is None:
            raise NotFoundError(f"artifact {artifact_id} not found")
        return ArtifactManifest.from_dict(json.loads(r[0]))

    def find_by_digest(self, digest: str) -> ModelArtifact | None:
        r = self.conn.execute("SELECT * FROM artifacts WHERE digest=?", (digest,)).fetchone()
        return self._row_to_artifact(r) if r else None

    def artifact_digests(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT digest FROM artifacts")}

    def lineage(self, artifact_id: str) -> list[str]:
        """All ancestors (breadth-first, deduplicated)."""
        out: list[str] = []
        frontier = [artifact_id]
        while frontier:
            nxt: list[str] = []
            for a in frontier:
                for (p,) in self.conn.execute("SELECT parent_id FROM artifact_edges WHERE child_id=?", (a,)):
                    if p not in out:
                        out.append(p)
                        nxt.append(p)
            frontier = nxt
        return out

    def register_dataset(self, snapshot: DatasetSnapshot, artifact_id: str, *, actor: str) -> None:
        art = self.get_artifact(artifact_id)
        if art.kind != "dataset":
            raise InvariantViolation("dataset snapshot must reference a dataset artifact")
        with write_transaction(self.conn):
            self.conn.execute(
                "INSERT INTO datasets(dataset_id, artifact_id, content_hash, source, license_id, splits_json, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (snapshot.id, artifact_id, snapshot.content_hash, snapshot.source, snapshot.license,
                 canonical_json({k: list(v) for k, v in snapshot.splits.items()}), utc_now()))
            self._audit(actor, "dataset.registered", "dataset", snapshot.id, {"artifact_id": artifact_id})

    def record_integrity_failure(self, digest: str, *, actor: str, detail: str) -> None:
        with write_transaction(self.conn):
            self._audit(actor, "artifact.integrity_failed", "digest", digest,
                        {"reason_code": ReasonCode.INTEGRITY_ERROR.value, "detail": detail[:2000]})

    def record_event(self, action: str, entity_type: str, entity_id: str, payload: dict[str, Any], *,
                     actor: str) -> int:
        with write_transaction(self.conn):
            return self._audit(actor, action, entity_type, entity_id, payload)

    # ------------------------------------------------------------------ approvals
    def record_approval(self, approval: Approval, *, actor: str) -> Approval:
        with write_transaction(self.conn):
            if self.conn.execute("SELECT 1 FROM artifacts WHERE artifact_id=?", (approval.candidate_id,)).fetchone() is None:
                raise NotFoundError(f"candidate {approval.candidate_id} is not registered")
            self.conn.execute(
                "INSERT INTO approvals(approval_id, candidate_id, approver, decision, gates_evidence_ref, policy_id,"
                " created_at) VALUES (?,?,?,?,?,?,?)",
                (approval.approval_id, approval.candidate_id, approval.approver, approval.decision.value,
                 approval.gates_evidence_ref, approval.policy_id, utc_now()))
            self._audit(actor, "approval.recorded", "approval", approval.approval_id,
                        {"candidate_id": approval.candidate_id, "decision": approval.decision.value,
                         "approver": approval.approver, "gates_evidence_ref": approval.gates_evidence_ref,
                         "policy_id": approval.policy_id})
        return approval

    def _get_approval(self, approval_id: str) -> Approval | None:
        r = self.conn.execute("SELECT * FROM approvals WHERE approval_id=?", (approval_id,)).fetchone()
        if r is None:
            return None
        return Approval(approval_id=r["approval_id"], candidate_id=r["candidate_id"], approver=r["approver"],
                        decision=ApprovalDecision(r["decision"]), gates_evidence_ref=r["gates_evidence_ref"],
                        policy_id=r["policy_id"])

    def get_approval(self, approval_id: str) -> Approval:
        a = self._get_approval(approval_id)
        if a is None:
            raise NotFoundError(f"approval {approval_id} not found")
        return a

    # ------------------------------------------------------------------ active pointer
    def active_pointer(self, name: str) -> ActivePointer | None:
        r = self.conn.execute("SELECT name, artifact_id, generation FROM active_pointers WHERE name=?", (name,)).fetchone()
        return ActivePointer(r[0], r[1], r[2]) if r else None

    def _swap(self, name: str, current: ActivePointer | None, artifact_id: str, expected: int, new_gen: int) -> None:
        if current is None:
            self.conn.execute("INSERT INTO active_pointers(name, artifact_id, generation, updated_at) VALUES (?,?,?,?)",
                              (name, artifact_id, new_gen, utc_now()))
            return
        cur = self.conn.execute(
            "UPDATE active_pointers SET artifact_id=?, generation=?, updated_at=? WHERE name=? AND generation=?",
            (artifact_id, new_gen, utc_now(), name, expected))
        if cur.rowcount != 1:  # defensive: cannot happen under BEGIN IMMEDIATE
            raise StaleGenerationError(name, expected, -1)

    def _insert_promotion(self, p: Promotion) -> None:
        self.conn.execute(
            "INSERT INTO promotions(promotion_id, pointer_name, action, artifact_id, previous_artifact_id,"
            " expected_generation, new_generation, approval_id, evidence_ref, actor, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (p.promotion_id, p.pointer_name, p.action.value, p.artifact_id, p.previous_artifact_id,
             p.expected_generation, p.new_generation, p.approval_id, p.evidence_ref, p.actor, utc_now()))

    def _require_artifact(self, artifact_id: str) -> None:
        if self.conn.execute("SELECT 1 FROM artifacts WHERE artifact_id=?", (artifact_id,)).fetchone() is None:
            raise NotFoundError(f"artifact {artifact_id} is not registered")

    def initialize_pointer(self, name: str, artifact_id: str, *, actor: str) -> Promotion:
        """Set the first active artifact (normally the verified original baseline). Generation 0 -> 1."""
        with write_transaction(self.conn):
            current = self.active_pointer(name)
            if current is not None:
                raise StaleGenerationError(name, 0, current.generation)
            self._require_artifact(artifact_id)
            p = Promotion(promotion_id="prm-" + uuid.uuid4().hex, pointer_name=name, action=PointerAction.INITIALIZE,
                          artifact_id=artifact_id, previous_artifact_id=None, expected_generation=0, new_generation=1,
                          approval_id=None, evidence_ref=None, actor=actor)
            self._swap(name, None, artifact_id, 0, 1)
            self._insert_promotion(p)
            self._audit(actor, "pointer.initialized", "pointer", name, {"artifact_id": artifact_id, "generation": 1})
        return p

    def promote(self, name: str, candidate_id: str, expected_generation: int, approval_id: str, *, actor: str,
                evidence_ref: str | None = None, trial_id: str | None = None) -> Promotion:
        """Compare-and-swap promotion. Exactly one of several concurrent callers with the same
        ``expected_generation`` succeeds; the others get ``StaleGenerationError``."""
        with write_transaction(self.conn):
            current = self.active_pointer(name)
            self._require_artifact(candidate_id)
            approval = self._get_approval(approval_id)
            new_gen = check_promotion(pointer_name=name, current=current, candidate_id=candidate_id,
                                      expected_generation=expected_generation, approval=approval,
                                      evidence_ref=evidence_ref)
            assert approval is not None
            if self.conn.execute("SELECT 1 FROM promotions WHERE approval_id=?", (approval_id,)).fetchone():
                raise PromotionRejected(f"approval {approval_id} was already used for a promotion")
            if trial_id is not None:
                trial = self._get_trial(trial_id)
                if trial.state is not TrialState.APPROVED:
                    raise PromotionRejected(f"trial {trial_id} is {trial.state.value}, not APPROVED")
                check_transition(trial.state, TrialState.PROMOTED)
                self._update_trial_state(trial, TrialState.PROMOTED)
            p = Promotion(promotion_id="prm-" + uuid.uuid4().hex, pointer_name=name, action=PointerAction.PROMOTE,
                          artifact_id=candidate_id, previous_artifact_id=current.artifact_id if current else None,
                          expected_generation=expected_generation, new_generation=new_gen, approval_id=approval_id,
                          evidence_ref=evidence_ref or approval.gates_evidence_ref, actor=actor)
            self._swap(name, current, candidate_id, expected_generation, new_gen)
            self._insert_promotion(p)
            self._audit(actor, "pointer.promoted", "pointer", name,
                        {"artifact_id": candidate_id, "previous_artifact_id": p.previous_artifact_id,
                         "generation": new_gen, "approval_id": approval_id, "evidence_ref": p.evidence_ref,
                         "trial_id": trial_id})
        return p

    def restore(self, name: str, target_id: str, expected_generation: int, *, actor: str, reason: str) -> Promotion:
        """Rollback: swap the pointer back to an artifact that was previously active (new generation)."""
        if not reason:
            raise InvariantViolation("restore requires a reason")
        with write_transaction(self.conn):
            current = self.active_pointer(name)
            history = {r[0] for r in self.conn.execute(
                "SELECT artifact_id FROM promotions WHERE pointer_name=?", (name,))}
            new_gen = check_restore(pointer_name=name, current=current, target_id=target_id,
                                    expected_generation=expected_generation, history=history)
            assert current is not None
            p = Promotion(promotion_id="prm-" + uuid.uuid4().hex, pointer_name=name, action=PointerAction.RESTORE,
                          artifact_id=target_id, previous_artifact_id=current.artifact_id,
                          expected_generation=expected_generation, new_generation=new_gen, approval_id=None,
                          evidence_ref=reason, actor=actor)
            self._swap(name, current, target_id, expected_generation, new_gen)
            self._insert_promotion(p)
            self._audit(actor, "pointer.restored", "pointer", name,
                        {"artifact_id": target_id, "previous_artifact_id": current.artifact_id,
                         "generation": new_gen, "reason": reason})
        return p

    def pointer_history(self, name: str) -> list[Promotion]:
        rows = self.conn.execute("SELECT * FROM promotions WHERE pointer_name=? ORDER BY new_generation", (name,))
        return [Promotion(promotion_id=r["promotion_id"], pointer_name=r["pointer_name"],
                          action=PointerAction(r["action"]), artifact_id=r["artifact_id"],
                          previous_artifact_id=r["previous_artifact_id"], expected_generation=r["expected_generation"],
                          new_generation=r["new_generation"], approval_id=r["approval_id"],
                          evidence_ref=r["evidence_ref"], actor=r["actor"]) for r in rows]

    # ------------------------------------------------------------------ trials
    def _get_trial(self, trial_id: str) -> Trial:
        r = self.conn.execute("SELECT * FROM trials WHERE trial_id=?", (trial_id,)).fetchone()
        if r is None:
            raise NotFoundError(f"trial {trial_id} not found")
        return Trial(id=r["trial_id"], trial_key=r["trial_key"], input_ids=tuple(json.loads(r["input_ids_json"])),
                     worker_id=r["worker_id"], config_digest=r["config_digest"], state=TrialState(r["state"]),
                     attempt=r["attempt"])

    def get_trial(self, trial_id: str) -> Trial:
        return self._get_trial(trial_id)

    def create_trial(self, trial: Trial, *, actor: str, plan_digest: str | None = None) -> tuple[Trial, bool]:
        """Idempotent on ``trial_key``: an existing trial with the same key is returned unchanged."""
        if trial.state is not TrialState.PLANNED or trial.attempt != 0:
            raise InvariantViolation("new trials start PLANNED with attempt 0")
        with write_transaction(self.conn):
            r = self.conn.execute("SELECT trial_id FROM trials WHERE trial_key=?", (trial.trial_key,)).fetchone()
            if r is not None:
                return self._get_trial(r[0]), False
            now = utc_now()
            self.conn.execute(
                "INSERT INTO trials(trial_id, trial_key, plan_digest, worker_id, config_digest, input_ids_json, state,"
                " attempt, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (trial.id, trial.trial_key, plan_digest, trial.worker_id, trial.config_digest,
                 canonical_json(list(trial.input_ids)), trial.state.value, 0, now, now))
            self._audit(actor, "trial.created", "trial", trial.id, {"trial_key": trial.trial_key})
        return trial, True

    def _update_trial_state(self, old: Trial, new_state: TrialState, *, attempt: int | None = None) -> None:
        cur = self.conn.execute(
            "UPDATE trials SET state=?, attempt=?, updated_at=? WHERE trial_id=? AND state=? AND attempt=?",
            (new_state.value, old.attempt if attempt is None else attempt, utc_now(), old.id, old.state.value,
             old.attempt))
        if cur.rowcount != 1:
            raise IllegalTransition(f"trial {old.id} changed concurrently")

    def transition_trial(self, trial_id: str, target: TrialState, *, actor: str) -> Trial:
        """Apply a domain-validated transition. Entering RUNNING opens a new attempt record."""
        if target is TrialState.PROMOTED:
            raise IllegalTransition("PROMOTED is only reachable through promote()")
        with write_transaction(self.conn):
            old = self._get_trial(trial_id)
            new = old.transition(target)
            self._update_trial_state(old, new.state, attempt=new.attempt)
            if new.attempt != old.attempt:
                self.conn.execute("INSERT INTO attempts(trial_id, attempt_no, state, started_at) VALUES (?,?,?,?)",
                                  (trial_id, new.attempt, AttemptState.RUNNING.value, utc_now()))
            if target in (TrialState.FAILED, TrialState.CANCELLED):
                self.conn.execute(
                    "UPDATE attempts SET state=?, reason_code=?, finished_at=? WHERE trial_id=? AND state='RUNNING'",
                    (AttemptState.CANCELLED.value if target is TrialState.CANCELLED else AttemptState.FAILED.value,
                     ReasonCode.CANCELLED.value if target is TrialState.CANCELLED else ReasonCode.FAILED_TEST.value,
                     utc_now(), trial_id))
            self._audit(actor, "trial.transition", "trial", trial_id,
                        {"from": old.state.value, "to": new.state.value, "attempt": new.attempt})
        return new

    def finish_attempt(self, trial_id: str, state: AttemptState, reason_code: ReasonCode, *, actor: str) -> Attempt:
        with write_transaction(self.conn):
            trial = self._get_trial(trial_id)
            r = self.conn.execute("SELECT * FROM attempts WHERE trial_id=? AND attempt_no=?",
                                  (trial_id, trial.attempt)).fetchone()
            if r is None:
                raise NotFoundError(f"no attempt {trial.attempt} for trial {trial_id}")
            old = Attempt(trial_id, r["attempt_no"], AttemptState(r["state"]),
                          ReasonCode(r["reason_code"]) if r["reason_code"] else None)
            new = old.finish(state, reason_code)
            self.conn.execute("UPDATE attempts SET state=?, reason_code=?, finished_at=? WHERE attempt_id=?",
                              (new.state.value, reason_code.value, utc_now(), r["attempt_id"]))
            self._audit(actor, "attempt.finished", "trial", trial_id,
                        {"attempt_no": new.attempt_no, "state": new.state.value, "reason_code": reason_code.value})
        return new

    def retry_trial(self, trial_id: str, *, max_attempts: int, actor: str) -> Trial:
        with write_transaction(self.conn):
            trial = self._get_trial(trial_id)
            r = self.conn.execute("SELECT * FROM attempts WHERE trial_id=? AND attempt_no=?",
                                  (trial_id, trial.attempt)).fetchone()
            if r is None:
                raise NotFoundError("no attempt to retry")
            failed = Attempt(trial_id, r["attempt_no"], AttemptState(r["state"]),
                             ReasonCode(r["reason_code"]) if r["reason_code"] else None)
            new = trial.retry(failed, max_attempts=max_attempts)
            self._update_trial_state(trial, new.state)
            self._audit(actor, "trial.retry", "trial", trial_id, {"failed_attempt": failed.attempt_no,
                                                                   "reason_code": failed.reason_code.value if failed.reason_code else None})
        return new

    def attempts(self, trial_id: str) -> list[Attempt]:
        rows = self.conn.execute("SELECT * FROM attempts WHERE trial_id=? ORDER BY attempt_no", (trial_id,))
        return [Attempt(trial_id, r["attempt_no"], AttemptState(r["state"]),
                        ReasonCode(r["reason_code"]) if r["reason_code"] else None) for r in rows]
