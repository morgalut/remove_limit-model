"""The single value every SDK call and every CLI command returns (spec stage S12).

One shape for success and failure: ``--json`` prints ``to_dict()``, a terminal prints
``render_text()``, and the process exit status is ``outcome.exit_code``. Nothing else decides
the exit status, so the text and the JSON can never disagree with it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from .exit_reasons import CliError, ExitReason

OUTCOME_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Outcome:
    command: str
    reason: ExitReason = ExitReason.OK
    message: str = ""
    causes: tuple[str, ...] = ()
    remedy: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.reason is ExitReason.OK

    @property
    def exit_code(self) -> int:
        return self.reason.code

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": OUTCOME_SCHEMA_VERSION,
            "kind": "cli_outcome",
            "command": self.command,
            "ok": self.ok,
            "message": self.message or self.reason.summary,
            "causes": list(self.causes),
            "remedy": self.remedy,
            "data": dict(self.data),
        }
        out.update(self.reason.to_dict())
        return out

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def render_text(self) -> str:
        head = "ok" if self.ok else "stopped"
        lines = [f"{self.command}: {head} ({self.reason.label}, exit {self.exit_code})"]
        rc = self.reason.reason_code
        lines.append(f"  reason_code: {rc.value if rc else 'none (no worker-taxonomy equivalent)'}")
        if self.message:
            lines.append(f"  {self.message}")
        for cause in self.causes:
            lines.append(f"  cause: {cause}")
        if self.remedy:
            lines.append(f"  next:  {self.remedy}")
        if self.reason.retryable:
            lines.append("  this reason is transient: the same request may be retried")
        return "\n".join(lines)

    @classmethod
    def failure(cls, command: str, error: CliError) -> "Outcome":
        return cls(command=command, reason=error.reason, message=error.message,
                   causes=error.causes, remedy=error.remedy, data=error.data)

    def with_data(self, **extra: Any) -> "Outcome":
        merged = dict(self.data)
        merged.update(extra)
        return Outcome(command=self.command, reason=self.reason, message=self.message,
                       causes=self.causes, remedy=self.remedy, data=merged)
