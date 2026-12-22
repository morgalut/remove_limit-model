"""Git subprocess adapter implementing ``RepositoryPort`` (spec section 06, stage S01).

Safety properties (AGENTS rules 2 and 7):
- argument lists only, never ``shell=True``;
- hooks disabled (``core.hooksPath=/dev/null``), credential helpers disabled, no terminal prompts;
- user/system Git config ignored (``GIT_CONFIG_GLOBAL=/dev/null``, ``GIT_CONFIG_NOSYSTEM=1``), so no
  url rewrites, filters (e.g. LFS smudge) or credential helpers from the host leak in;
- transports are allow-listed via ``protocol.allow=never``: offline mode permits only local paths
  (``file``); online mode additionally permits ``https`` and nothing else;
- offline mode rejects every non-local URL before spawning Git (``NetworkDisabledError``);
- auto-gc/maintenance disabled; submodules are never fetched; no vendored code is run.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from ...domain.errors import NetworkDisabledError, ReasonCode
from ...ports.repository import (
    IntegrityError,
    OverwriteRefused,
    RefEntry,
    RemoteInfo,
    RepositoryError,
    TreeEntry,
)

GIT = "git"
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_REDIRECT = re.compile(r"warning: redirecting to (\S+)")
DEFAULT_TIMEOUT = 4 * 3600  # large mirrors (pytorch) over a slow link


def is_local_url(url: str) -> bool:
    return url.startswith("file://") or os.path.isabs(url)


def _tail(text: str, n: int = 1500) -> str:
    text = text.strip()
    return text if len(text) <= n else "..." + text[-n:]


class GitSubprocessAdapter:
    """RepositoryPort over the ``git`` CLI. ``offline=True`` is the default (spec: offline by default)."""

    def __init__(self, *, offline: bool = True, timeout: int = DEFAULT_TIMEOUT, git: str = GIT) -> None:
        self.offline = offline
        self.timeout = timeout
        self.git = git

    # ---- process plumbing -------------------------------------------------
    def _config_args(self) -> list[str]:
        cfg = [
            "core.hooksPath=/dev/null",
            "credential.helper=",
            "core.fsmonitor=false",
            "gc.auto=0",
            "maintenance.auto=false",
            "advice.detachedHead=false",
            "init.defaultBranch=main",
            "protocol.allow=never",
            "protocol.file.allow=always",
        ]
        if not self.offline:
            cfg.append("protocol.https.allow=always")
        out: list[str] = []
        for c in cfg:
            out += ["-c", c]
        return out

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update({
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_ASKPASS": "/bin/false",
            "SSH_ASKPASS": "/bin/false",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "LC_ALL": "C",
        })
        return env

    def command(self, args: list[str], *, cwd: Path | None = None) -> list[str]:
        base = [self.git] + self._config_args()
        if cwd is not None:
            base += ["-C", str(cwd)]
        return base + args

    def _run(self, args: list[str], *, cwd: Path | None = None, input: bytes | None = None,
             timeout: int | None = None, text: bool = True) -> subprocess.CompletedProcess:
        cmd = self.command(args, cwd=cwd)
        try:
            proc = subprocess.run(  # noqa: S603 - argument list, no shell
                cmd, input=input, capture_output=True, env=self._env(),
                timeout=timeout or self.timeout, check=False, shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RepositoryError(f"git {' '.join(args[:2])} timed out after {exc.timeout}s", ReasonCode.TIMEOUT) from exc
        if text:
            proc = subprocess.CompletedProcess(proc.args, proc.returncode,
                                               proc.stdout.decode("utf-8", "replace"),
                                               proc.stderr.decode("utf-8", "replace"))
        if proc.returncode != 0:
            stderr = proc.stderr if isinstance(proc.stderr, str) else proc.stderr.decode("utf-8", "replace")
            raise RepositoryError(f"git {' '.join(args[:2])} exited {proc.returncode}: {_tail(stderr)}")
        return proc

    def _check_url(self, url: str) -> None:
        if is_local_url(url):
            return
        if self.offline:
            raise NetworkDisabledError(f"offline mode: refusing non-local repository URL {url!r}")
        if not url.startswith("https://"):
            raise RepositoryError(f"only https:// remotes are allowed in online mode, got {url!r}")

    @staticmethod
    def _must_not_exist(path: Path) -> None:
        if os.path.lexists(path):
            raise OverwriteRefused(f"refusing to overwrite existing path {path}")

    # ---- RepositoryPort ---------------------------------------------------
    def version(self) -> str:
        return self._run(["--version"]).stdout.strip()

    def remote_info(self, url: str) -> RemoteInfo:
        self._check_url(url)
        proc = self._run(["ls-remote", "--symref", url, "HEAD"])
        default_branch = None
        for line in proc.stdout.splitlines():
            m = re.match(r"^ref: refs/heads/(\S+)\tHEAD$", line)
            if m:
                default_branch = m.group(1)
        red = _REDIRECT.search(proc.stderr)
        resolved = red.group(1).rstrip("/") if red else None
        return RemoteInfo(default_branch=default_branch, resolved_url=resolved, redirect_observed=bool(red))

    def create_mirror(self, url: str, dest: Path, default_branch: str | None) -> RemoteInfo:
        self._check_url(url)
        self._must_not_exist(dest)
        self._run(["init", "--bare", "-q", str(dest)])
        self._run(["config", "remote.origin.url", url], cwd=dest)
        self._run(["config", "--add", "remote.origin.fetch", "+refs/heads/*:refs/heads/*"], cwd=dest)
        self._run(["config", "--add", "remote.origin.fetch", "+refs/tags/*:refs/tags/*"], cwd=dest)
        self._run(["config", "remote.origin.tagOpt", "--no-tags"], cwd=dest)
        proc = self._run(["fetch", "--prune", "--no-recurse-submodules", "origin"], cwd=dest)
        if default_branch:
            self.resolve_revision(dest, f"refs/heads/{default_branch}")
            self._run(["symbolic-ref", "HEAD", f"refs/heads/{default_branch}"], cwd=dest)
        red = _REDIRECT.search(proc.stderr)
        return RemoteInfo(default_branch=default_branch,
                          resolved_url=red.group(1).rstrip("/") if red else None,
                          redirect_observed=bool(red))

    def remote_url(self, repo: Path) -> str | None:
        try:
            return self._run(["config", "--get", "remote.origin.url"], cwd=repo).stdout.strip() or None
        except RepositoryError:
            return None

    def default_branch(self, repo: Path) -> str | None:
        try:
            ref = self._run(["symbolic-ref", "-q", "HEAD"], cwd=repo).stdout.strip()
        except RepositoryError:
            return None
        return ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else None

    def fsck(self, repo: Path) -> None:
        try:
            self._run(["fsck", "--full", "--no-dangling", "--no-progress"], cwd=repo)
        except RepositoryError as exc:
            raise IntegrityError(f"fsck failed for {repo}: {exc}") from exc

    def resolve_revision(self, repo: Path, ref: str = "HEAD") -> str:
        rev = self._run(["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], cwd=repo).stdout.strip()
        if not _HEX40.match(rev):
            raise RepositoryError(f"could not resolve {ref!r} in {repo}")
        return rev

    def list_refs(self, repo: Path) -> list[RefEntry]:
        out = self._run(["for-each-ref", "--format=%(objectname) %(refname)"], cwd=repo).stdout
        refs = [RefEntry(*line.split(" ", 1)) for line in out.splitlines() if line.strip()]
        return sorted(refs, key=lambda r: r.refname)

    def create_bundle(self, repo: Path, bundle: Path) -> None:
        self._must_not_exist(bundle)
        self._run(["bundle", "create", "-q", str(bundle), "--all"], cwd=repo)

    def verify_bundle(self, bundle: Path, repo: Path | None = None) -> None:
        try:
            if repo is not None:
                self._run(["bundle", "verify", "-q", str(bundle)], cwd=repo)
                return
            with tempfile.TemporaryDirectory(prefix="bundle-verify-") as tmp:
                self._run(["init", "--bare", "-q", tmp])
                self._run(["bundle", "verify", "-q", str(bundle)], cwd=Path(tmp))
        except RepositoryError as exc:
            raise IntegrityError(f"bundle verify failed for {bundle}: {exc}") from exc

    def bundle_heads(self, bundle: Path) -> list[RefEntry]:
        try:
            out = self._run(["bundle", "list-heads", str(bundle)]).stdout
        except RepositoryError as exc:
            raise IntegrityError(f"cannot read bundle heads of {bundle}: {exc}") from exc
        refs = [RefEntry(*line.split(" ", 1)) for line in out.splitlines() if line.strip()]
        return sorted(refs, key=lambda r: r.refname)

    def _checkout_detached(self, repo: Path, rev: str) -> None:
        self._run(["checkout", "-q", "--detach", rev], cwd=repo)
        head = self.resolve_revision(repo, "HEAD")
        if head != rev:
            raise IntegrityError(f"checkout of {rev} produced HEAD {head}")

    def clone_working_copy(self, mirror: Path, dest: Path, rev: str) -> None:
        """``clone --shared`` (alternates onto the mirror; ADR-002 deviation), detached at ``rev``."""
        self._must_not_exist(dest)
        mirror = Path(mirror).resolve()
        self._run(["clone", "-q", "--shared", "--no-checkout", "--no-recurse-submodules", str(mirror), str(dest)])
        self._run(["remote", "set-url", "origin", str(mirror)], cwd=dest)
        self._checkout_detached(dest, rev)

    def clone_from_bundle(self, bundle: Path, dest: Path, rev: str) -> None:
        self._must_not_exist(dest)
        self._run(["clone", "-q", "--no-checkout", "--no-recurse-submodules", str(Path(bundle).resolve()), str(dest)])
        self.fsck(dest)
        self._checkout_detached(dest, rev)

    def tree(self, repo: Path, rev: str) -> list[TreeEntry]:
        out = self._run(["ls-tree", "-r", "-l", "-z", "--full-tree", rev], cwd=repo, text=False).stdout
        entries: list[TreeEntry] = []
        for rec in out.split(b"\0"):
            if not rec:
                continue
            meta, path = rec.split(b"\t", 1)
            mode, typ, obj, size = meta.decode().split(maxsplit=3)
            entries.append(TreeEntry(mode=mode, type=typ, objectname=obj,
                                     size=None if size.strip() == "-" else int(size),
                                     path=path.decode("utf-8", "surrogateescape")))
        return entries

    def read_blobs(self, repo: Path, objectnames: list[str]) -> dict[str, bytes]:
        if not objectnames:
            return {}
        uniq = list(dict.fromkeys(objectnames))
        out = self._run(["cat-file", "--batch"], cwd=repo, input=("\n".join(uniq) + "\n").encode(), text=False).stdout
        result: dict[str, bytes] = {}
        pos = 0
        for oid in uniq:
            nl = out.index(b"\n", pos)
            header = out[pos:nl].decode().split()
            if len(header) != 3 or header[0] != oid:
                raise IntegrityError(f"unexpected cat-file header {header!r} for {oid}")
            size = int(header[2])
            start = nl + 1
            result[oid] = out[start:start + size]
            pos = start + size + 1
        return result

    def attribute(self, repo: Path, rev: str, attr: str, paths: list[str]) -> dict[str, str]:
        if not paths:
            return {}
        data = b"\0".join(p.encode("utf-8", "surrogateescape") for p in paths) + b"\0"
        out = self._run(["check-attr", "--source", rev, "-z", "--stdin", attr], cwd=repo,
                        input=data, text=False).stdout
        parts = out.split(b"\0")
        result: dict[str, str] = {}
        for i in range(0, len(parts) - 2, 3):
            result[parts[i].decode("utf-8", "surrogateescape")] = parts[i + 2].decode()
        return result

    def config_blob(self, repo: Path, objectname: str) -> list[tuple[str, str]]:
        out = self._run(["config", "--blob", objectname, "-z", "--list"], cwd=repo).stdout
        pairs = []
        for rec in out.split("\0"):
            if rec:
                key, _, value = rec.partition("\n")
                pairs.append((key, value))
        return pairs


def remove_partial(path: Path) -> None:
    """Delete an incomplete temporary directory/file created by this adapter's caller."""
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.unlink(path)
