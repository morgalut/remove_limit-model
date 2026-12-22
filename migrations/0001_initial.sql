-- S03 initial registry schema (spec section 13 "SQLite and audit").
-- Applied by llm_optimizer.infrastructure.persistence.migrations inside one transaction.
-- Never edit an applied migration: its sha256 is recorded in schema_version and re-checked.

CREATE TABLE repositories (
    repo_id      TEXT PRIMARY KEY,
    source_url   TEXT NOT NULL UNIQUE,
    track        TEXT NOT NULL CHECK (track IN ('preferred', 'research', 'archive_only')),
    created_at   TEXT NOT NULL
);

CREATE TABLE source_revisions (
    revision_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id      TEXT NOT NULL REFERENCES repositories(repo_id),
    commit_sha   TEXT NOT NULL,
    tree_digest  TEXT,
    recorded_at  TEXT NOT NULL,
    UNIQUE (repo_id, commit_sha)
);

-- Rows are inserted only after the CAS object is fully published (rename + fsync done).
CREATE TABLE artifacts (
    artifact_id   TEXT PRIMARY KEY,
    digest        TEXT NOT NULL UNIQUE CHECK (digest LIKE 'sha256:%' AND length(digest) = 71),
    kind          TEXT NOT NULL CHECK (kind IN ('model', 'dataset', 'adapter', 'report')),
    name          TEXT NOT NULL DEFAULT '',
    base_id       TEXT REFERENCES artifacts(artifact_id),
    architecture  TEXT,
    dtype         TEXT,
    license_id    TEXT,
    size_bytes    INTEGER NOT NULL CHECK (size_bytes >= 0),
    file_count    INTEGER NOT NULL CHECK (file_count >= 1),
    manifest_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);

CREATE TABLE artifact_edges (
    child_id   TEXT NOT NULL REFERENCES artifacts(artifact_id),
    parent_id  TEXT NOT NULL REFERENCES artifacts(artifact_id),
    relation   TEXT NOT NULL DEFAULT 'derived_from',
    PRIMARY KEY (child_id, parent_id, relation),
    CHECK (child_id <> parent_id)
);

CREATE TABLE datasets (
    dataset_id    TEXT PRIMARY KEY,
    artifact_id   TEXT NOT NULL UNIQUE REFERENCES artifacts(artifact_id),
    content_hash  TEXT NOT NULL,
    source        TEXT NOT NULL,
    license_id    TEXT NOT NULL,
    splits_json   TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE TABLE runtimes (
    runtime_id    TEXT PRIMARY KEY,
    profile       TEXT NOT NULL,
    wheel_digest  TEXT NOT NULL,
    entrypoint    TEXT NOT NULL,
    limits_json   TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);

CREATE TABLE benchmark_specs (
    spec_id          TEXT PRIMARY KEY,
    digest           TEXT NOT NULL UNIQUE,
    definition_json  TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

CREATE TABLE trials (
    trial_id       TEXT PRIMARY KEY,
    trial_key      TEXT NOT NULL UNIQUE,
    plan_digest    TEXT,
    worker_id      TEXT NOT NULL,
    config_digest  TEXT NOT NULL,
    input_ids_json TEXT NOT NULL,
    state          TEXT NOT NULL CHECK (state IN ('PLANNED','QUEUED','RUNNING','EVALUATING','ACCEPTED','REJECTED',
                                                  'INCONCLUSIVE','APPROVED','PROMOTED','FAILED','CANCELLED')),
    attempt        INTEGER NOT NULL DEFAULT 0 CHECK (attempt >= 0),
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);

CREATE TABLE attempts (
    attempt_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id     TEXT NOT NULL REFERENCES trials(trial_id),
    attempt_no   INTEGER NOT NULL CHECK (attempt_no >= 1),
    state        TEXT NOT NULL CHECK (state IN ('RUNNING','SUCCEEDED','FAILED','CANCELLED')),
    reason_code  TEXT,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    UNIQUE (trial_id, attempt_no)
);

CREATE TABLE scores (
    score_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    trial_id          TEXT REFERENCES trials(trial_id),
    candidate_id      TEXT NOT NULL REFERENCES artifacts(artifact_id),
    baseline_id       TEXT NOT NULL REFERENCES artifacts(artifact_id),
    evaluator_id      TEXT NOT NULL,
    benchmark_spec_id TEXT REFERENCES benchmark_specs(spec_id),
    results_json      TEXT NOT NULL,
    evidence_ref      TEXT,
    created_at        TEXT NOT NULL
);

CREATE TABLE approvals (
    approval_id        TEXT PRIMARY KEY,
    candidate_id       TEXT NOT NULL REFERENCES artifacts(artifact_id),
    approver           TEXT NOT NULL,
    decision           TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
    gates_evidence_ref TEXT NOT NULL,
    policy_id          TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    CHECK (decision <> 'approved' OR length(gates_evidence_ref) > 0)
);

CREATE TABLE active_pointers (
    name         TEXT PRIMARY KEY,
    artifact_id  TEXT NOT NULL REFERENCES artifacts(artifact_id),
    generation   INTEGER NOT NULL CHECK (generation >= 1),
    updated_at   TEXT NOT NULL
);

CREATE TABLE promotions (
    promotion_id         TEXT PRIMARY KEY,
    pointer_name         TEXT NOT NULL,
    action               TEXT NOT NULL CHECK (action IN ('initialize', 'promote', 'restore')),
    artifact_id          TEXT NOT NULL REFERENCES artifacts(artifact_id),
    previous_artifact_id TEXT REFERENCES artifacts(artifact_id),
    expected_generation  INTEGER NOT NULL,
    new_generation       INTEGER NOT NULL CHECK (new_generation = expected_generation + 1),
    approval_id          TEXT REFERENCES approvals(approval_id),
    evidence_ref         TEXT,
    actor                TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    UNIQUE (pointer_name, new_generation),
    CHECK (action <> 'promote' OR approval_id IS NOT NULL)
);

CREATE TABLE resource_leases (
    lease_id      TEXT PRIMARY KEY,
    holder        TEXT NOT NULL,
    resource      TEXT NOT NULL,
    amount        REAL NOT NULL CHECK (amount >= 0),
    acquired_at   TEXT NOT NULL,
    heartbeat_at  TEXT NOT NULL,
    expires_at    TEXT NOT NULL,
    released_at   TEXT
);

-- Append-only, hash-chained audit trail.
CREATE TABLE audit_events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    event_uuid   TEXT NOT NULL UNIQUE,
    ts           TEXT NOT NULL,
    actor        TEXT NOT NULL,
    action       TEXT NOT NULL,
    entity_type  TEXT NOT NULL,
    entity_id    TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash    TEXT NOT NULL,
    event_hash   TEXT NOT NULL UNIQUE
);

-- Written in the same transaction as the audit event; drained to the JSONL log after commit.
CREATE TABLE outbox (
    outbox_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id      INTEGER NOT NULL UNIQUE REFERENCES audit_events(event_id),
    topic         TEXT NOT NULL,
    payload_json  TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    delivered_at  TEXT
);

CREATE INDEX idx_outbox_pending ON outbox(delivered_at, outbox_id);
CREATE INDEX idx_promotions_pointer ON promotions(pointer_name, new_generation);
CREATE INDEX idx_attempts_trial ON attempts(trial_id);

-- Immutability triggers (ADR-005, AGENTS rule 5).
CREATE TRIGGER audit_events_no_update BEFORE UPDATE ON audit_events
BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;
CREATE TRIGGER audit_events_no_delete BEFORE DELETE ON audit_events
BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END;

CREATE TRIGGER artifacts_no_update BEFORE UPDATE ON artifacts
BEGIN SELECT RAISE(ABORT, 'artifacts are immutable'); END;
CREATE TRIGGER artifacts_no_delete BEFORE DELETE ON artifacts
BEGIN SELECT RAISE(ABORT, 'artifacts are immutable'); END;

CREATE TRIGGER artifact_edges_no_update BEFORE UPDATE ON artifact_edges
BEGIN SELECT RAISE(ABORT, 'lineage is immutable'); END;
CREATE TRIGGER artifact_edges_no_delete BEFORE DELETE ON artifact_edges
BEGIN SELECT RAISE(ABORT, 'lineage is immutable'); END;

CREATE TRIGGER approvals_no_update BEFORE UPDATE ON approvals
BEGIN SELECT RAISE(ABORT, 'approvals are immutable'); END;
CREATE TRIGGER approvals_no_delete BEFORE DELETE ON approvals
BEGIN SELECT RAISE(ABORT, 'approvals are immutable'); END;

CREATE TRIGGER promotions_no_update BEFORE UPDATE ON promotions
BEGIN SELECT RAISE(ABORT, 'promotions are immutable'); END;
CREATE TRIGGER promotions_no_delete BEFORE DELETE ON promotions
BEGIN SELECT RAISE(ABORT, 'promotions are immutable'); END;

CREATE TRIGGER attempts_no_delete BEFORE DELETE ON attempts
BEGIN SELECT RAISE(ABORT, 'attempts are never deleted'); END;
CREATE TRIGGER attempts_finished_immutable BEFORE UPDATE ON attempts
WHEN OLD.state <> 'RUNNING'
BEGIN SELECT RAISE(ABORT, 'finished attempts are immutable'); END;

CREATE TRIGGER outbox_payload_immutable BEFORE UPDATE OF event_id, topic, payload_json, created_at ON outbox
BEGIN SELECT RAISE(ABORT, 'outbox payload is immutable'); END;
CREATE TRIGGER outbox_no_delete BEFORE DELETE ON outbox
BEGIN SELECT RAISE(ABORT, 'outbox rows are retained'); END;

CREATE TRIGGER active_pointer_generation_monotonic BEFORE UPDATE ON active_pointers
WHEN NEW.generation <> OLD.generation + 1
BEGIN SELECT RAISE(ABORT, 'active pointer generation must increase by exactly one'); END;
CREATE TRIGGER active_pointer_no_delete BEFORE DELETE ON active_pointers
BEGIN SELECT RAISE(ABORT, 'active pointers are never deleted'); END;
