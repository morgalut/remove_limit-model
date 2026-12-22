"""Local Git fixture repositories for S01 tests (no network). Built with the git CLI, isolated config."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from tests._support import ROOT

from llm_optimizer.domain.artifacts import Track
from llm_optimizer.domain.catalog import CatalogEntry
from llm_optimizer.infrastructure.preservation import GitSubprocessAdapter, PreservationService
from llm_optimizer.infrastructure.schema_validation import load_schema

SCHEMA = load_schema(ROOT / "schemas", "source_revision")
LFS_OID = "sha256:" + "ab" * 32


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
                "GIT_AUTHOR_NAME": "fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
                "GIT_COMMITTER_NAME": "fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
                "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z", "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z"})
    return env


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "init.defaultBranch=main", *args], cwd=cwd, env=_env(), check=True,
                          capture_output=True, text=True).stdout.strip()


def make_upstream(base: Path, name: str = "upstream", *, submodule: bool = False, lfs: bool = False) -> Path:
    repo = base / name
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "README.md").write_text("fixture\n")
    (repo / "LICENSE").write_text("MIT License fixture\n")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("raise SystemExit('vendored code must never run')\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial")
    git(repo, "tag", "-a", "v1.0", "-m", "release 1.0")
    git(repo, "branch", "dev")
    git(repo, "checkout", "-q", "dev")
    (repo / "dev.txt").write_text("dev branch\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "dev work")
    git(repo, "tag", "light-dev")
    git(repo, "checkout", "-q", "main")
    (repo / "NOTICE").write_text("notice\n")
    if lfs:
        (repo / ".gitattributes").write_text("*.bin filter=lfs diff=lfs merge=lfs -text\n")
        (repo / "weights.bin").write_text(f"version https://git-lfs.github.com/spec/v1\noid {LFS_OID}\nsize 123456\n")
    if submodule:
        (repo / ".gitmodules").write_text('[submodule "third_party/dep"]\n\tpath = third_party/dep\n'
                                          '\turl = https://example.invalid/dep.git\n')
        git(repo, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},third_party/dep")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "main work")
    # a hook in the upstream must never run anywhere
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text("#!/bin/sh\ntouch \"$HOME/S01_HOOK_RAN\"\nexit 1\n")
    hook.chmod(0o755)
    return repo


def entry(repo_id: str, url: str, track: Track = Track.RESEARCH) -> CatalogEntry:
    return CatalogEntry(repo_id=repo_id, source_url=url, track=track, executable=False,
                        license_decision="pending", observed_license="MIT")


def service(root: Path, **kw) -> PreservationService:
    kw.setdefault("disk_floor_bytes", 0)
    return PreservationService(GitSubprocessAdapter(offline=True), root, schema=SCHEMA,
                               attempts_dir=root / "attempts", **kw)
