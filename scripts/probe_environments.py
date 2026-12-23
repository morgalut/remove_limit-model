#!/usr/bin/env python3
"""Write manifests/runtime/environments.json by probing per-repository interpreters.

    python3 scripts/probe_environments.py            # report what would be written
    python3 scripts/probe_environments.py --write    # write the manifest

Why this is a script and not part of the core resolver: probing needs a subprocess, and
``infrastructure/runtime/environments.py`` must stay a pure function of its inputs so a reviewer can
read a resolution decision out of a diff. The split also means the manifest is a reviewed artifact:
it changes only when somebody runs this and commits the result.

What the probe does **not** do:

* It never imports vendor code. Inside each interpreter it calls ``importlib.util.find_spec`` (which
  locates a module without executing it) and ``importlib.metadata.version`` (which reads
  ``*.dist-info/METADATA``). Neither runs vendor ``__init__``.
* It never probes an ``archive_only`` repository. Those nine are filtered out of the candidate list
  before any subprocess starts, and the resolver refuses them again on load — the filter here is
  convenience, the refusal there is the control.
* It installs nothing and reaches no network. ``PIP_NO_INDEX`` is set for the child regardless.

Exit status: 0 when the probe completed, 1 when an interpreter failed to answer.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.domain.artifacts import Track  # noqa: E402
from llm_optimizer.domain.catalog import load_catalog  # noqa: E402
from llm_optimizer.infrastructure.build.profile import host_report  # noqa: E402
from llm_optimizer.infrastructure.runtime.environments import (  # noqa: E402
    MANIFEST_RELPATH,
    MANIFEST_SCHEMA_VERSION,
)

#: repo_id -> the import names that repository provides. Only repositories this project actually
#: drives need an entry; anything absent is probed for its own name only and will simply report
#: nothing, which is the honest outcome for a repository with no integration yet.
PROVIDES: dict[str, tuple[str, ...]] = {
    "arcee-ai__mergekit": ("mergekit",),
    "huggingface__peft": ("peft",),
    "huggingface__trl": ("trl",),
    "unslothai__unsloth": ("unsloth",),
    "axolotl-ai-cloud__axolotl": ("axolotl",),
    "hiyouga__llamafactory": ("llamafactory",),
    "openrlhf__openrlhf": ("openrlhf",),
    "verl-project__verl": ("verl",),
    "tanganke__fusion_bench": ("fusion_bench",),
    "vgel__repeng": ("repeng",),
    "stanfordnlp__pyvene": ("pyvene",),
    "andyzoujm__representation-engineering": ("repe",),
    "eleutherai__lm-evaluation-harness": ("lm_eval",),
    "evalplus__evalplus": ("evalplus",),
    "livecodebench__livecodebench": ("lcb_runner",),
    "ukgovernmentbeis__inspect_ai": ("inspect_ai",),
    "vllm-project__vllm": ("vllm",),
    "optuna__optuna": ("optuna",),
    "argilla-io__distilabel": ("distilabel",),
    "pytorch__pytorch": ("torch",),
    "safetensors__safetensors": ("safetensors",),
    "huggingface__accelerate": ("accelerate",),
    "deepspeedai__deepspeed": ("deepspeed",),
    "bitsandbytes-foundation__bitsandbytes": ("bitsandbytes",),
    "dao-ailab__flash-attention": ("flash_attn",),
    "mlflow__mlflow": ("mlflow",),
    "ray-project__ray": ("ray",),
    "zjunlp__easyedit": ("easyeditor",),
    "transformerlensorg__transformerlens": ("transformer_lens",),
}

#: Shared libraries recorded for every environment, so a reviewer can see the stack a worker got.
BASELINE_MODULES: tuple[str, ...] = ("torch", "transformers", "safetensors", "datasets",
                                     "accelerate", "numpy")

#: Logical profile -> whether it requires an accelerator. Capability contracts name these; the
#: profile matrix in configs/profiles/profiles.json names *host* profiles. Recording the join here
#: keeps it out of call-time inference (S12 finding F-2).
LOGICAL_PROFILES: dict[str, bool] = {
    "behavior-research-profile": False,
    "eval-profile": False,
    "merge-cpu-profile": False,
    "search-cpu-profile": False,
    "teacher-profile": False,
    "inference-gpu-profile": True,
    "train-gpu-profile": True,
}

# A stdlib-only snippet run inside each interpreter. find_spec locates without importing;
# importlib.metadata reads dist-info. Neither executes vendor code.
PROBE_SOURCE = r"""
import importlib.metadata as md, importlib.util as u, json, sys
names = json.loads(sys.argv[1])
out = {}
for name in names:
    try:
        if u.find_spec(name) is None:
            continue
    except (ImportError, ValueError):
        continue
    try:
        out[name] = md.version(name)
    except Exception:
        out[name] = "present"
print(json.dumps({"python": ".".join(str(p) for p in sys.version_info[:3]),
                  "prefix": sys.prefix, "base_prefix": sys.base_prefix, "found": out}))
"""


def probe(interpreter: Path, modules: tuple[str, ...], *, timeout: float) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PIP_", "HTTP_", "HTTPS_"))}
    env.update({"PIP_NO_INDEX": "1", "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1"})
    proc = subprocess.run([str(interpreter), "-I", "-c", PROBE_SOURCE, json.dumps(list(modules))],
                          capture_output=True, text=True, timeout=timeout, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{interpreter} exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
    return json.loads(proc.stdout)


def logical_profiles_for(repo_ids: set[str], capability_profiles: list[tuple[str, frozenset[str]]],
                         *, accelerator: bool) -> list[str]:
    """Logical profiles this environment can serve.

    A profile is served when *at least one* capability carrying it has all of its providers in this
    environment. Per capability, not per profile: several capabilities share ``merge-cpu-profile``
    with different providers, and unioning them would demand mergekit and peft of an environment
    that only needs one of them.

    A GPU-only profile is not claimed on a host with no accelerator. That keeps the manifest a
    statement about this host, which is what it is.
    """
    out: set[str] = set()
    for profile, providers in capability_profiles:
        if not providers or not providers <= repo_ids:
            continue
        if LOGICAL_PROFILES.get(profile, False) and not accelerator:
            continue
        out.add(profile)
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true", help="write the manifest; default is a dry run")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    root: Path = args.root.resolve()

    catalog = load_catalog(root / "manifests/repositories/catalog.json")
    archived = {e.repo_id for e in catalog if e.track is Track.ARCHIVE_ONLY}

    # (logical profile, providers) per capability contract — deliberately not aggregated.
    capability_profiles: list[tuple[str, frozenset[str]]] = []
    for path in sorted((root / "configs/capabilities").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        capability_profiles.append((doc["runtime_profile_id"], frozenset(doc["provider_repo_ids"])))

    host = host_report()
    host_profile_id = host.get("profile", {}).get("profile_id")
    accelerator = bool(host.get("gpu", {}).get("gpu_detected"))

    all_modules = tuple(dict.fromkeys(
        [name for rid, names in sorted(PROVIDES.items()) if rid not in archived for name in names]
        + list(BASELINE_MODULES)))

    environments = []
    failures = 0
    for entry in catalog:
        if entry.repo_id in archived:
            continue
        interpreter = root / "environments" / entry.repo_id / "bin" / "python"
        if not interpreter.is_file():
            continue
        # Probe every import name any catalogued repository provides, not just this one's: an
        # environment often satisfies a sibling as a transitive dependency (the mergekit venv also
        # holds peft), and that is exactly what lets a multi-provider capability resolve.
        modules = all_modules
        try:
            result = probe(interpreter, modules, timeout=args.timeout)
        except Exception as exc:  # noqa: BLE001 - one bad interpreter must not lose the rest
            print(f"FAILED  {entry.repo_id}: {exc}", file=sys.stderr)
            failures += 1
            continue

        found = result["found"]
        # Which catalogued repositories this interpreter genuinely satisfies, by import name.
        served = sorted(rid for rid, names in PROVIDES.items()
                        if rid not in archived and names and all(n in found for n in names))
        if entry.repo_id not in served:
            print(f"SKIP    {entry.repo_id}: its own import name is not present in {interpreter}")
            continue
        record = {
            "environment_id": f"env-{entry.repo_id}",
            "interpreter": str(interpreter.relative_to(root)),
            "python_version": result["python"],
            # sys.prefix is what actually distinguishes "their own interpreter" (AGENTS.md rule 1).
            # The executable cannot: a venv's bin/python is a symlink to the base interpreter, so
            # every environment here and the core interpreter are literally the same binary. The
            # prefix is the environment; recording it lets the resolver refuse core's own prefix.
            "prefix": result["prefix"],
            "base_prefix": result["base_prefix"],
            "repo_ids": served,
            "logical_profiles": logical_profiles_for(set(served), capability_profiles,
                                                     accelerator=accelerator),
            "distributions": dict(sorted(found.items())),
            "provenance": {
                "probed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "probe": "importlib.util.find_spec + importlib.metadata.version; no import of vendor code",
                "host_profile_id": host_profile_id,
                "accelerator_present": accelerator,
                "created_by": "scripts/setup_vendor_environments.py --online-fallback",
                "compliance_note": (
                    "These interpreters were created by an online, source-build install run that "
                    "AGENTS.md rules 2 and 7 forbid, before any licence decision existed (D-05). "
                    "Recording them here does not approve them; execution remains blocked by the "
                    "licence and capability-verification gates."),
            },
        }
        environments.append(record)
        print(f"OK      {entry.repo_id}: serves {served}, profiles "
              f"{record['logical_profiles'] or '[]'}")

    doc = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "note": ("Reviewed interpreters that may host a capability worker. Deny by default: the "
                 "resolver uses this file and nothing else. Archive-only repositories are never "
                 "listed and are refused on load by identity and by path."),
        "host": {"profile_id": host_profile_id, "accelerator_present": accelerator},
        "logical_profiles": {k: {"requires_accelerator": v} for k, v in sorted(LOGICAL_PROFILES.items())},
        "excluded_archive_only": sorted(archived),
        "environments": environments,
    }
    target = root / MANIFEST_RELPATH
    if args.write:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"\nwrote {target.relative_to(root)} with {len(environments)} environment(s)")
    else:
        print(f"\ndry run: {len(environments)} environment(s) would be written to "
              f"{target.relative_to(root)}; pass --write")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
