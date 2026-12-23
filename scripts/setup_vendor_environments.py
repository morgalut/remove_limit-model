#!/usr/bin/env python3
"""Prepare one venv per eligible preserved repo; install via S02 gates or opt-in fallback.

Default invocation preserves S02 offline gating: an install needs an approved
catalog decision, a matching human decision record, and a per-repository hashed
lock and wheelhouse. Archive-only sources never enter the default workflow.

Opt-in flags allow targeting specific repos (--repo), bypassing catalog/manifest
gates (--bypass-gates, optionally with --include-archive-only), and installing
directly from vendor/<repo_id> or its requirements.txt when offline lock/wheels
are absent (--online-fallback).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_optimizer.domain.license import (  # noqa: E402
    LicenseDecision,
    LicenseDecisionStatus,
    allows_execution,
)
from llm_optimizer.domain.errors import DomainError  # noqa: E402
from llm_optimizer.infrastructure.build.install_plan import (  # noqa: E402
    OfflineInstallBlocked,
    execute_plan,
    plan_offline_install,
)
from llm_optimizer.infrastructure.build.profile import detect_host_profile  # noqa: E402

OPEN_SOURCE_LABELS = frozenset({
    "MIT", "Apache-2.0", "LGPL-3.0", "BSD-3-Clause", "AGPL-3.0",
    "Apache-2.0 / AGPL-3.0",
})
SAFE_ID = re.compile(r"[a-z0-9][a-z0-9_-]*\Z")
INSTALLED_MARKER = ".installed_online"


def load_decisions(path: Path) -> dict[str, LicenseDecision]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["decisions"]
    decisions = [LicenseDecision.from_dict(row) for row in rows]
    if len({d.component for d in decisions}) != len(decisions):
        raise ValueError("duplicate licence decision component")
    return {d.component: d for d in decisions}


def selected_repositories(
    root: Path,
    *,
    bypass_gates: bool = False,
    include_archive_only: bool = False,
    only_repos: set[str] | None = None,
) -> list[tuple[dict, str]]:
    catalog = json.loads(
        (root / "manifests/repositories/catalog.json").read_text(encoding="utf-8")
    )
    result: list[tuple[dict, str]] = []
    seen: set[str] = set()

    for entry in catalog["repositories"]:
        repo_id = entry["repo_id"]
        if not SAFE_ID.fullmatch(repo_id):
            raise ValueError(f"unsafe repository ID: {repo_id!r}")
        if only_repos is not None and repo_id not in only_repos:
            continue
        seen.add(repo_id)

        source = root / "vendor" / repo_id
        if entry.get("track") == "archive_only" and not (
            bypass_gates and include_archive_only
        ):
            result.append((entry, "archive_only"))
        elif not bypass_gates and entry.get("observed_license") not in OPEN_SOURCE_LABELS:
            result.append((entry, "open_source_not_established"))
        elif bypass_gates:
            if source.is_symlink():
                result.append((entry, "source_symlink"))
            elif not source.is_dir():
                result.append((entry, "source_missing"))
            else:
                result.append((entry, "eligible"))
        else:
            manifest_path = root / "manifests/repositories" / f"{repo_id}.json"
            if not manifest_path.is_file():
                result.append((entry, "source_manifest_missing"))
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["status"] != "READY":
                result.append((entry, f"source_{manifest['status'].lower()}"))
            elif source.is_symlink():
                result.append((entry, "source_symlink"))
            elif not source.is_dir():
                result.append((entry, "source_missing"))
            elif (manifest.get("working_copy") or {}).get("path") != f"vendor/{repo_id}":
                result.append((entry, "source_manifest_mismatch"))
            else:
                result.append((entry, "eligible"))

    if only_repos is not None:
        unknown = sorted(only_repos - seen)
        if unknown:
            raise ValueError(f"unknown repository ID(s): {', '.join(unknown)}")
    return result


def python_minor_version(python_exe: str) -> str:
    out = subprocess.check_output(
        [python_exe, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
        text=True,
    )
    return out.strip()


def prepare_env(
    root: Path,
    repo_id: str,
    *,
    python_exe: str = sys.executable,
    expected_minor: str | None = None,
    recreate: bool = False,
) -> Path:
    envs_root = (root / "environments").resolve()
    target = root / "environments" / repo_id
    python = target / "bin/python"
    if target.is_symlink():
        raise ValueError(f"environment path is a symlink: {target}")
    if recreate and target.exists():
        if target.resolve().parent != envs_root:
            raise ValueError(f"refusing to delete unexpected path: {target}")
        shutil.rmtree(target)
    if python.is_file():
        if expected_minor is not None:
            actual_minor = python_minor_version(str(python))
            if actual_minor != expected_minor:
                raise ValueError(
                    f"existing venv is Python {actual_minor}, expected {expected_minor}; "
                    f"pass --recreate-venv to rebuild"
                )
        return python
    if target.exists():
        raise ValueError(f"environment exists without Python: {target}")
    subprocess.run(
        [python_exe, "-m", "venv", str(target)],
        check=True,
        env={**os.environ, "PIP_NO_INDEX": "1"},
    )
    if not python.is_file():
        raise RuntimeError(f"venv did not create {python}")
    return python


def check_free_space(paths: list[Path], min_free_gb: float) -> tuple[bool, float, Path]:
    seen_devs: set[int] = set()
    worst_free = float("inf")
    worst_path = paths[0]
    for path in paths:
        probe = path if path.exists() else path.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        dev = os.stat(probe).st_dev
        if dev in seen_devs:
            continue
        seen_devs.add(dev)
        free_gb = shutil.disk_usage(probe).free / (1024 ** 3)
        if free_gb < worst_free:
            worst_free = free_gb
            worst_path = probe
    return (worst_free >= min_free_gb, worst_free, worst_path)


def install_from_source(
    python: Path,
    source: Path,
    *,
    timeout: int,
    editable: bool = False,
    no_cache_dir: bool = False,
    pip_cache_dir: Path | None = None,
    tmp_dir: Path | None = None,
    use_uv: bool = False,
) -> tuple[str, int, int, str]:
    # Strip PIP_NO_INDEX so pip/uv can resolve dependencies from an index if needed.
    env = {k: v for k, v in os.environ.items() if k != "PIP_NO_INDEX"}
    if tmp_dir is not None:
        env["TMPDIR"] = str(tmp_dir)
    if no_cache_dir:
        env["PIP_NO_CACHE_DIR"] = "1"
    elif pip_cache_dir is not None:
        if use_uv:
            env["UV_CACHE_DIR"] = str(pip_cache_dir)
        else:
            env["PIP_CACHE_DIR"] = str(pip_cache_dir)

    has_pkg = any(
        (source / marker).is_file()
        for marker in ("pyproject.toml", "setup.py", "setup.cfg")
    )
    req_file = source / "requirements.txt"

    if use_uv:
        base_cmd = ["uv", "pip", "install", "--python", str(python)]
        if no_cache_dir:
            base_cmd.append("--no-cache")
        check_cmd = ["uv", "pip", "check", "--python", str(python)]
    else:
        base_cmd = [str(python), "-m", "pip", "install"]
        if no_cache_dir:
            base_cmd.append("--no-cache-dir")
        check_cmd = [str(python), "-m", "pip", "check"]

    if has_pkg:
        install_cmd = [*base_cmd]
        if editable:
            install_cmd.append("-e")
        install_cmd.append(str(source))
    elif req_file.is_file():
        install_cmd = [*base_cmd, "-r", str(req_file)]
    else:
        return ("no_install_spec", 0, 0, "")

    proc = subprocess.run(
        install_cmd,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    install_code = proc.returncode
    check_code = 0
    detail = ""
    if install_code == 0:
        check_proc = subprocess.run(
            check_cmd,
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        check_code = check_proc.returncode
        if check_code != 0:
            lines = (check_proc.stderr or check_proc.stdout).strip().splitlines()
            detail = lines[-1] if lines else ""
    else:
        lines = (proc.stderr or proc.stdout).strip().splitlines()
        detail = lines[-1] if lines else ""
    return ("ok", install_code, check_code, detail)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="create venvs without attempting installs",
    )
    parser.add_argument(
        "--decisions", type=Path,
        help="reviewed licence decisions JSON; default: configs/licenses/decisions.json",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--repo", action="append", metavar="REPO_ID",
        help="limit processing to specific repository ID(s); repeatable",
    )
    parser.add_argument(
        "--bypass-gates", action="store_true",
        help="skip catalog license and manifest READY gates when vendor/<repo_id> exists",
    )
    parser.add_argument(
        "--include-archive-only", action="store_true",
        help="with --bypass-gates, also include track=archive_only repos present in vendor/",
    )
    parser.add_argument(
        "--online-fallback", action="store_true",
        help="when offline lock/wheelhouse is missing, install from vendor/<repo_id>",
    )
    parser.add_argument(
        "--editable", action="store_true",
        help="with --online-fallback, install Python packages in editable (-e) mode",
    )
    parser.add_argument(
        "--python", metavar="EXECUTABLE",
        help="Python executable to use when creating venvs (e.g. python3.12)",
    )
    parser.add_argument(
        "--recreate-venv", action="store_true",
        help="delete and recreate target venv(s) before installing",
    )
    parser.add_argument(
        "--skip-installed", action="store_true",
        help=f"skip online installs when {INSTALLED_MARKER} already exists in the venv",
    )
    parser.add_argument(
        "--no-cache-dir", action="store_true",
        help="disable pip/uv download caching during online fallback installs",
    )
    parser.add_argument(
        "--pip-cache-dir", type=Path,
        help="store pip/uv cache in this directory (put on same FS as environments/ for uv hardlinks)",
    )
    parser.add_argument(
        "--tmp-dir", type=Path,
        help="set TMPDIR for pip/uv unpacking and builds",
    )
    parser.add_argument(
        "--min-free-gb", type=float, default=0.0,
        help="stop online installs if free disk space drops below this threshold (GiB)",
    )
    parser.add_argument(
        "--use-uv", action="store_true",
        help="use 'uv pip install' instead of pip (hardlinks identical wheels on same FS)",
    )
    args = parser.parse_args(argv)

    if args.include_archive_only and not args.bypass_gates:
        parser.error("--include-archive-only requires --bypass-gates")
    if args.no_cache_dir and args.pip_cache_dir:
        parser.error("--no-cache-dir and --pip-cache-dir are mutually exclusive")
    if args.use_uv and not shutil.which("uv"):
        parser.error("--use-uv requested, but 'uv' was not found on PATH")

    python_exe = sys.executable
    expected_minor: str | None = None
    if args.python:
        resolved = shutil.which(args.python)
        if not resolved:
            parser.error(f"python executable not found: {args.python}")
        python_exe = resolved
        expected_minor = python_minor_version(python_exe)

    tmp_dir: Path | None = None
    if args.tmp_dir:
        tmp_dir = args.tmp_dir.resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)
    pip_cache_dir: Path | None = None
    if args.pip_cache_dir:
        pip_cache_dir = args.pip_cache_dir.resolve()
        pip_cache_dir.mkdir(parents=True, exist_ok=True)

    root = args.root.resolve()
    decisions_path = args.decisions or root / "configs/licenses/decisions.json"
    decisions = load_decisions(decisions_path)
    profile = detect_host_profile()
    only_repos = set(args.repo) if args.repo else None
    counts: dict[str, int] = {}
    incomplete = False

    approved_statuses = {
        LicenseDecisionStatus.APPROVED_PRIVATE_USE.value,
        LicenseDecisionStatus.APPROVED_REDISTRIBUTION.value,
    }

    space_paths = [root / "environments", tmp_dir or Path(os.environ.get("TMPDIR", "/tmp"))]
    if pip_cache_dir is not None:
        space_paths.append(pip_cache_dir)

    stop_for_space = False
    for entry, eligibility in selected_repositories(
        root,
        bypass_gates=args.bypass_gates,
        include_archive_only=args.include_archive_only,
        only_repos=only_repos,
    ):
        repo_id = entry["repo_id"]
        if eligibility != "eligible":
            status = f"SKIPPED:{eligibility}"
            incomplete |= eligibility.startswith("source_")
        else:
            try:
                python = prepare_env(
                    root,
                    repo_id,
                    python_exe=python_exe,
                    expected_minor=expected_minor,
                    recreate=args.recreate_venv,
                )
                marker = python.parent.parent / INSTALLED_MARKER
                license_ok = args.bypass_gates or (
                    entry.get("license_decision") in approved_statuses
                    and allows_execution(decisions.get(repo_id))
                )
                if args.prepare_only:
                    status = "PREPARED"
                elif not license_ok:
                    status = "BLOCKED:LICENSE_BLOCKED"
                else:
                    lock = root / "dependencies/locks" / f"{repo_id}.txt"
                    wheels = root / "dependencies/wheels" / repo_id
                    if lock.is_file() and wheels.is_dir():
                        plan = plan_offline_install(
                            venv_python=python,
                            wheelhouse=wheels,
                            lock_path=lock,
                            profile=profile,
                            license_decisions=decisions,
                        )
                        result = execute_plan(plan, timeout=args.timeout)
                        install_code = result["install_exit_code"]
                        check_code = result["check_exit_code"]
                        status = (
                            "INSTALLED"
                            if install_code == 0 and check_code == 0
                            else f"FAILED:install={install_code},pip_check={check_code}"
                        )
                    elif args.online_fallback:
                        if args.skip_installed and marker.is_file():
                            status = "SKIPPED:already_installed"
                        else:
                            if args.min_free_gb > 0:
                                ok, free_gb, mount = check_free_space(space_paths, args.min_free_gb)
                                if not ok:
                                    status = (
                                        f"BLOCKED:LOW_DISK_SPACE:{free_gb:.1f}GB"
                                        f"<{args.min_free_gb:.1f}GB@{mount}"
                                    )
                                    stop_for_space = True
                            if not stop_for_space:
                                source = root / "vendor" / repo_id
                                kind, install_code, check_code, detail = install_from_source(
                                    python,
                                    source,
                                    timeout=args.timeout,
                                    editable=args.editable,
                                    no_cache_dir=args.no_cache_dir,
                                    pip_cache_dir=pip_cache_dir,
                                    tmp_dir=tmp_dir,
                                    use_uv=args.use_uv,
                                )
                                if kind == "no_install_spec":
                                    status = "SKIPPED:no_install_spec"
                                elif install_code == 0 and check_code == 0:
                                    marker.write_text("ok\n", encoding="utf-8")
                                    status = "INSTALLED:online"
                                else:
                                    suffix = f":{detail}" if detail else ""
                                    status = (
                                        f"FAILED:install={install_code},"
                                        f"pip_check={check_code}{suffix}"
                                    )
                    else:
                        status = "BLOCKED:OFFLINE_MISSING_DEP"
            except OfflineInstallBlocked as exc:
                status = f"BLOCKED:{exc.reason_code.value}"
            except (
                OSError,
                ValueError,
                RuntimeError,
                DomainError,
                subprocess.SubprocessError,
            ) as exc:
                status = f"FAILED:{type(exc).__name__}:{exc}"

        incomplete |= status.startswith(("BLOCKED:", "FAILED:"))
        bucket = status.split(":", 1)[0]
        counts[bucket] = counts.get(bucket, 0) + 1
        print(f"{repo_id}\t{status}", flush=True)
        if stop_for_space:
            break

    print("SUMMARY " + json.dumps(counts, sort_keys=True))
    return 2 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())