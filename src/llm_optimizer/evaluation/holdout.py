"""Sealed holdout custody (spec sections 12, 13, 14).

Rules enforced here:
* Only a holder of the vault's evaluator token can read holdout tasks or results. Planner and
  optimizer roles are refused (``HoldoutAccessDenied``), so holdout data can never feed selection.
* A holdout is probed at most once per release attempt (second probe -> ``HoldoutProbeRefused``).
* An inconclusive or failed holdout closes the release attempt and burns the holdout: new
  experiments need an independent release set/protocol rather than probing the same holdout.
* Sealed files are written once (``open(..., "x")``, mode 0400) and verified by digest on read.
* Every access decision is appended to an append-only JSONL ledger.

In-process token checks are a guard, not a security boundary: real custody additionally needs OS
permissions (holdout directory owned by a separate evaluator account, mode 0700) - see analysis.md.
"""

from __future__ import annotations

import hmac
import json
import os
import secrets
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from ..domain.canonical import canonical_json, digest_of
from ..domain.errors import InvariantViolation, PolicyViolation


class Role(str, Enum):
    EVALUATOR = "evaluator"
    PLANNER = "planner"
    OPTIMIZER = "optimizer"
    REVIEWER = "reviewer"


class HoldoutAccessDenied(PolicyViolation):
    pass


class HoldoutProbeRefused(PolicyViolation):
    pass


@dataclass(frozen=True)
class RoleToken:
    role: Role
    secret: str = ""

    def __repr__(self) -> str:  # never leak the secret into logs
        return f"RoleToken(role={self.role.value!r})"


def role_token(role: Role) -> RoleToken:
    """Non-evaluator tokens carry no secret and can never read the vault."""
    if role is Role.EVALUATOR:
        raise PolicyViolation("evaluator tokens are only issued by HoldoutVault.create")
    return RoleToken(role)


class HoldoutVault:
    LEDGER = "ledger.jsonl"

    def __init__(self, root: Path, evaluator_secret: str) -> None:
        self.root = Path(root)
        self._secret = evaluator_secret

    @classmethod
    def create(cls, root: Path) -> tuple["HoldoutVault", RoleToken]:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        os.chmod(root, 0o700)
        secret = secrets.token_hex(32)
        return cls(root, secret), RoleToken(Role.EVALUATOR, secret)

    # ------------------------------------------------------------------ access control
    def _require_evaluator(self, token: Any, action: str, holdout_id: str) -> None:
        ok = (isinstance(token, RoleToken) and token.role is Role.EVALUATOR
              and hmac.compare_digest(token.secret.encode(), self._secret.encode()))
        if not ok:
            role = token.role.value if isinstance(token, RoleToken) else type(token).__name__
            self._append({"event": "access_denied", "action": action, "holdout_id": holdout_id, "role": role})
            raise HoldoutAccessDenied(f"role {role!r} may not {action} holdout {holdout_id!r}")

    def _dir(self, holdout_id: str) -> Path:
        if not holdout_id or "/" in holdout_id or holdout_id.startswith("."):
            raise InvariantViolation(f"invalid holdout id {holdout_id!r}")
        return self.root / holdout_id

    def _append(self, record: dict[str, Any]) -> None:
        with open(self.root / self.LEDGER, "a", encoding="utf-8") as fh:
            fh.write(canonical_json(record) + "\n")

    def _ledger(self) -> list[dict[str, Any]]:
        p = self.root / self.LEDGER
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _write_once(path: Path, payload: Any) -> str:
        data = canonical_json(payload)
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(data)
        os.chmod(path, 0o400)
        return digest_of(payload)

    # ------------------------------------------------------------------ sealing / reading
    def seal(self, holdout_id: str, spec: dict[str, Any], tasks: list[dict[str, Any]], token: Any) -> str:
        self._require_evaluator(token, "seal", holdout_id)
        d = self._dir(holdout_id)
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            raise InvariantViolation(f"holdout {holdout_id!r} already sealed (immutable)") from None
        tasks_digest = self._write_once(d / "tasks.json", tasks)
        manifest = {"holdout_id": holdout_id, "spec": spec, "tasks_digest": tasks_digest,
                    "n_tasks": len(tasks)}
        self._write_once(d / "manifest.json", manifest)
        self._append({"event": "sealed", "holdout_id": holdout_id, "tasks_digest": tasks_digest})
        return tasks_digest

    def public_manifest(self, holdout_id: str) -> dict[str, Any]:
        """Safe for any role: identity and digest only, no tasks, no spec body, no results."""
        m = json.loads((self._dir(holdout_id) / "manifest.json").read_text(encoding="utf-8"))
        return {"holdout_id": m["holdout_id"], "tasks_digest": m["tasks_digest"], "n_tasks": m["n_tasks"]}

    def read_tasks(self, holdout_id: str, token: Any) -> list[dict[str, Any]]:
        self._require_evaluator(token, "read", holdout_id)
        d = self._dir(holdout_id)
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        tasks = json.loads((d / "tasks.json").read_text(encoding="utf-8"))
        if digest_of(tasks) != manifest["tasks_digest"]:
            raise InvariantViolation(f"holdout {holdout_id!r} integrity failure")
        self._append({"event": "read", "holdout_id": holdout_id})
        return tasks

    # ------------------------------------------------------------------ probes
    def begin_evaluation(self, holdout_id: str, release_attempt_id: str, token: Any) -> str:
        self._require_evaluator(token, "evaluate", holdout_id)
        if not (self._dir(holdout_id) / "manifest.json").exists():
            raise InvariantViolation(f"unknown holdout {holdout_id!r}")
        ledger = self._ledger()
        closed = {r["release_attempt_id"] for r in ledger
                  if r["event"] == "outcome" and r["status"] != "PASS"}
        burned = {r["holdout_id"] for r in ledger if r["event"] == "outcome" and r["status"] != "PASS"}
        probed = {(r["holdout_id"], r["release_attempt_id"]) for r in ledger if r["event"] == "probe"}
        reason = None
        if release_attempt_id in closed:
            reason = "release_attempt_closed"
        elif holdout_id in burned:
            reason = "holdout_burned_after_non_pass"
        elif (holdout_id, release_attempt_id) in probed:
            reason = "holdout_already_probed_in_attempt"
        if reason:
            self._append({"event": "probe_refused", "holdout_id": holdout_id,
                          "release_attempt_id": release_attempt_id, "reason": reason})
            raise HoldoutProbeRefused(f"{reason}: holdout {holdout_id!r}, attempt {release_attempt_id!r}")
        probe_id = digest_of({"holdout": holdout_id, "attempt": release_attempt_id})
        self._append({"event": "probe", "holdout_id": holdout_id, "release_attempt_id": release_attempt_id,
                      "probe_id": probe_id})
        return probe_id

    def record_outcome(self, holdout_id: str, release_attempt_id: str, status: str, token: Any,
                       result: dict[str, Any] | None = None) -> None:
        self._require_evaluator(token, "record outcome for", holdout_id)
        if status not in {"PASS", "FAIL", "INCONCLUSIVE"}:
            raise InvariantViolation(f"invalid holdout outcome {status!r}")
        ledger = self._ledger()
        if not any(r["event"] == "probe" and r["holdout_id"] == holdout_id
                   and r["release_attempt_id"] == release_attempt_id for r in ledger):
            raise InvariantViolation("outcome recorded without a probe")
        if any(r["event"] == "outcome" and r["holdout_id"] == holdout_id
               and r["release_attempt_id"] == release_attempt_id for r in ledger):
            raise InvariantViolation("outcome already recorded (immutable)")
        if result is not None:
            res_dir = self._dir(holdout_id) / "results"
            res_dir.mkdir(mode=0o700, exist_ok=True)
            self._write_once(res_dir / f"{digest_of(release_attempt_id)[7:23]}.json", result)
        self._append({"event": "outcome", "holdout_id": holdout_id,
                      "release_attempt_id": release_attempt_id, "status": status})

    def read_results(self, holdout_id: str, token: Any) -> list[dict[str, Any]]:
        self._require_evaluator(token, "read results of", holdout_id)
        res_dir = self._dir(holdout_id) / "results"
        if not res_dir.exists():
            return []
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(res_dir.glob("*.json"))]

    def attempt_closed(self, release_attempt_id: str) -> bool:
        return any(r["event"] == "outcome" and r["release_attempt_id"] == release_attempt_id
                   and r["status"] != "PASS" for r in self._ledger())
