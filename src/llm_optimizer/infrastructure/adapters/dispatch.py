"""Capability -> worker package binding (vendor integration, stage S15).

The routing layer decides *which* methods should run; the resolver in
``infrastructure/runtime/environments.py`` decides *where* they may run. This module answers the
third question: *what code drives this capability*. Without it the executor would have to guess, and
a guess here means running one vendor's engine under another vendor's name.

The table is explicit and closed. A capability with no worker package is a **refusal with a reason**,
never a silent no-op and never a fallback onto a worker that happens to accept the request shape.
Three distinct refusals, because they call for three different actions:

``no_worker_package``
    Nothing drives this vendor yet. The action is to write the worker package.

``implementation_not_driven``
    A worker exists for the capability's *zone* but not for its engine. ``training.sft.unsloth``,
    ``training.sft.axolotl`` and ``training.sft.llamafactory`` are the live cases: the training
    worker drives trl/peft and, since the provenance fix in ``run_training.py``, refuses any other
    ``implementation`` rather than running trl under their name. Routing them to that worker would
    produce a guaranteed ``FAILED_TEST``, so the table does not pretend they are dispatchable. The
    action is a worker package per engine.

``superseded_by_core_search``
    ``search.optuna`` only. The specification permits "Optuna **or** deterministic bounded search",
    and ``application/optimizer.py`` implements the latter because core is stdlib-only (ADR-001,
    ADR-008). Choosing the permitted alternative is not a judgement that Optuna is worse, and the
    door stays open: driving Optuna would need an out-of-process worker, which does not exist.

No archive-only capability can appear here, because none can be registered as a capability at all
(``CapabilityRegistry`` refuses it). The table is keyed by ``capability_id`` and asserted against the
shipped contracts by test, so adding a contract without deciding how it executes fails the suite
rather than passing unnoticed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from ...domain.capability import Capability


class DispatchKind(str, Enum):
    """Which worker package drives a capability."""

    TRAINING = "training"
    FUSION = "fusion"
    EVALUATION = "evaluation"
    BEHAVIOR = "behavior"


class RefusalReason(str, Enum):
    NO_WORKER_PACKAGE = "no_worker_package"
    IMPLEMENTATION_NOT_DRIVEN = "implementation_not_driven"
    SUPERSEDED_BY_CORE_SEARCH = "superseded_by_core_search"


#: Worker package entry points, relative to the repository root.
WORKER_SCRIPTS: dict[DispatchKind, Path] = {
    DispatchKind.TRAINING: Path("worker-packages/training/run_training.py"),
    DispatchKind.FUSION: Path("worker-packages/fusion/run_merge.py"),
    DispatchKind.EVALUATION: Path("worker-packages/evaluation/run_eval.py"),
    DispatchKind.BEHAVIOR: Path("worker-packages/behavior/run_control_vector.py"),
}

#: capability_id -> the worker package that drives it.
DISPATCH_TABLE: dict[str, DispatchKind] = {
    "merge.linear.mergekit": DispatchKind.FUSION,
    "merge.slerp.mergekit": DispatchKind.FUSION,
    "merge.ties.mergekit": DispatchKind.FUSION,
    "merge.dare.mergekit": DispatchKind.FUSION,
    "merge.adapter.peft": DispatchKind.FUSION,
    "training.sft.trl_peft": DispatchKind.TRAINING,
    "training.preference.trl_peft": DispatchKind.TRAINING,
    "eval.general.lm_eval": DispatchKind.EVALUATION,
    "eval.code.evalplus": DispatchKind.EVALUATION,
    "behavior.style.repeng": DispatchKind.BEHAVIOR,
}

#: capability_id -> (refusal, detail). Every contract not in DISPATCH_TABLE must be here.
REFUSALS: dict[str, tuple[RefusalReason, str]] = {
    "training.sft.unsloth": (
        RefusalReason.IMPLEMENTATION_NOT_DRIVEN,
        "the training worker drives the trl/peft backend and refuses any other implementation so "
        "the candidate manifest cannot claim a provenance that is not true; Unsloth needs its own "
        "worker package"),
    "training.sft.axolotl": (
        RefusalReason.IMPLEMENTATION_NOT_DRIVEN,
        "Axolotl is configuration-file driven and would need its own worker package; the training "
        "worker refuses a non-trl implementation rather than substituting one"),
    "training.sft.llamafactory": (
        RefusalReason.IMPLEMENTATION_NOT_DRIVEN,
        "LLaMA-Factory would need its own worker package; the training worker refuses a non-trl "
        "implementation rather than substituting one"),
    "eval.code.livecodebench": (
        RefusalReason.NO_WORKER_PACKAGE,
        "no evaluation backend for LiveCodeBench; its contest-window protocol differs from the "
        "lm-eval/EvalPlus path the evaluation worker drives"),
    "eval.agent.inspect_ai": (
        RefusalReason.NO_WORKER_PACKAGE,
        "no worker package drives Inspect AI; agent-task evaluation is a separate contract"),
    "inference.paged_kv.vllm": (
        RefusalReason.NO_WORKER_PACKAGE,
        "no worker package drives vLLM; a paged-KV serving capability needs a long-lived server "
        "contract rather than the one-shot JSON request these workers use"),
    "teacher.datagen.distilabel": (
        RefusalReason.NO_WORKER_PACKAGE,
        "no worker package drives distilabel; teacher data generation also needs an approved local "
        "teacher model (constraint 'local_teacher_approved')"),
    "search.optuna": (
        RefusalReason.SUPERSEDED_BY_CORE_SEARCH,
        "core implements the deterministic bounded search the specification permits as the "
        "alternative to Optuna (application/optimizer.py, ADR-001/ADR-008); driving Optuna would "
        "need an out-of-process worker, which does not exist"),
}


@dataclass(frozen=True)
class Dispatch:
    """How a capability executes, or why it does not."""

    capability_id: str
    kind: DispatchKind | None
    script: Path | None
    refusal: RefusalReason | None
    detail: str

    @property
    def dispatchable(self) -> bool:
        return self.kind is not None

    def script_path(self, root: Path) -> Path | None:
        return None if self.script is None else Path(root) / self.script

    def to_dict(self) -> dict[str, Any]:
        return {"capability_id": self.capability_id,
                "kind": self.kind.value if self.kind else None,
                "script": str(self.script) if self.script else None,
                "refusal": self.refusal.value if self.refusal else None,
                "detail": self.detail}


class UndispatchedCapability(KeyError):
    """A capability contract exists but the table says nothing about it — a gap, not a refusal."""


def dispatch_for(capability: Capability | str) -> Dispatch:
    """Bind one capability to a worker package, or state why it has none.

    Raises :class:`UndispatchedCapability` when a contract appears in neither table. That is
    deliberately loud: silently treating an unknown contract as "no worker" would let a new
    capability ship with nobody having decided how it runs.
    """
    cid = capability if isinstance(capability, str) else capability.capability_id
    kind = DISPATCH_TABLE.get(cid)
    if kind is not None:
        return Dispatch(cid, kind, WORKER_SCRIPTS[kind], None,
                        f"driven by {WORKER_SCRIPTS[kind]}")
    refusal = REFUSALS.get(cid)
    if refusal is not None:
        return Dispatch(cid, None, None, refusal[0], refusal[1])
    raise UndispatchedCapability(
        f"{cid} appears in neither DISPATCH_TABLE nor REFUSALS; decide how it executes before "
        f"shipping its contract")


def dispatch_all(capabilities: Mapping[str, Capability] | Any) -> dict[str, Dispatch]:
    ids = (sorted(capabilities) if isinstance(capabilities, Mapping)
           else sorted(c.capability_id for c in capabilities))
    return {cid: dispatch_for(cid) for cid in ids}


__all__ = ["DISPATCH_TABLE", "Dispatch", "DispatchKind", "REFUSALS", "RefusalReason",
           "UndispatchedCapability", "WORKER_SCRIPTS", "dispatch_all", "dispatch_for"]
