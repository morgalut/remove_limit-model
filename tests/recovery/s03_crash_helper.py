"""Child process that dies at a chosen point, to create a real crash state on disk.

Run as a subprocess by tests/recovery/test_s03_recovery.py; never imported by the suite.

    python3 -I s03_crash_helper.py <src_dir> <store_root> <db_path> <source_dir> <fault_point>

``fault_point`` is one of:
  staged      - die after staging is fsynced, before the atomic publish rename
  published   - die after the publish rename, before the registry row is inserted
  mid_commit  - die inside an open write transaction, after an INSERT

The process is terminated with ``os._exit`` so no cleanup handler, ``finally`` block or
atexit hook can tidy up: the filesystem and database are left exactly as a power loss
would leave them.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    src_dir, store_root, db_path, source_dir, fault_point = sys.argv[1:6]
    sys.path.insert(0, src_dir)

    from llm_optimizer.domain.model_artifact import ModelArtifact, artifact_id_for
    from llm_optimizer.infrastructure.persistence.cas import ContentAddressedStore
    from llm_optimizer.infrastructure.persistence.sqlite import SqliteRegistry, write_transaction

    migrations = Path(src_dir).parent / "migrations"

    if fault_point == "mid_commit":
        registry = SqliteRegistry(db_path, migrations_dir=migrations)
        with write_transaction(registry.conn):
            registry.conn.execute(
                "INSERT INTO artifacts(artifact_id, digest, kind, name, size_bytes, file_count, manifest_json,"
                " metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
                ("art-" + "9" * 32, "sha256:" + "9" * 64, "model", "never-committed", 1, 1, "{}", "{}",
                 "2026-01-01T00:00:00Z"))
            os._exit(9)  # power loss with the transaction open
        return 1  # unreachable

    def fault_hook(point: str, _path: Path) -> None:
        if point == fault_point:
            sys.stdout.flush()
            os._exit(9)

    store = ContentAddressedStore(store_root, fault_hook=fault_hook)
    stored = store.import_path(Path(source_dir), "model")
    # Only reached when fault_point was not triggered: finish the registration.
    registry = SqliteRegistry(db_path, migrations_dir=migrations)
    artifact = ModelArtifact(id=artifact_id_for(stored.digest), digest=stored.digest, kind="model",
                             size_bytes=stored.manifest.total_size, file_count=len(stored.manifest.files))
    registry.register_artifact(artifact, stored.manifest, actor="child")
    print(stored.digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
