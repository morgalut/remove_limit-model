"""Load acceptance policies from disk with schema validation and anti-relaxation checks."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain.errors import PolicyViolation
from ..domain.policy import AcceptancePolicy
from ..infrastructure.schema_validation import load_schema, validate

REFERENCE_POLICY_RELPATH = Path("configs/policies/quality-safety-v1.json")


def load_policy(path: Path, *, schemas_dir: Path, reference: AcceptancePolicy | None = None) -> AcceptancePolicy:
    """Validate ``path`` against ``schemas/policy.json`` and the domain floors.

    If ``reference`` is given (normally the pinned quality-safety-v1 policy), any relaxation versus
    the reference is refused. Raises ``PolicyViolation``; never returns a relaxed policy.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyViolation(f"cannot read policy {path}: {exc}") from exc
    errors = validate(raw, load_schema(Path(schemas_dir), "policy"))
    if errors:
        raise PolicyViolation(f"policy {path} fails schema validation: {errors}")
    policy = AcceptancePolicy.from_dict(raw)
    if reference is not None:
        relaxed = policy.relaxations_versus(reference)
        if relaxed:
            raise PolicyViolation(f"policy {policy.policy_id} relaxes {reference.policy_id}: {relaxed}")
    return policy


def load_reference_policy(repo_root: Path) -> AcceptancePolicy:
    return load_policy(Path(repo_root) / REFERENCE_POLICY_RELPATH, schemas_dir=Path(repo_root) / "schemas")
