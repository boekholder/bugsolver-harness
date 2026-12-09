from __future__ import annotations
import re, threading
from pathlib import Path

from repository.repo_config import RepoConfig
from sandbox.git_util import git
from sandbox.workspace_util import rmtree

# https://..., ssh://..., git@host:org/repo.git  (a Windows path "C:\..." does not match)
_REMOTE = re.compile(r"^(?:[a-z][a-z0-9+.-]*://|[\w.-]+@[\w.-]+:)", re.I)


def is_remote(url: str) -> bool:
    return bool(_REMOTE.match(url))


class RepoSource:
    """Resolves a RepoConfig to a local git directory that `git archive` can read."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir.resolve()
        self._synced: set[str] = set()
        self._lock = threading.Lock()

    def resolve(self, repo: RepoConfig, commit: str) -> Path:
        src = self._local(repo) if not is_remote(repo.url) else self._mirror(repo)
        try:
            git("cat-file", "-e", f"{commit}^{{commit}}", cwd=src)
        except RuntimeError:
            raise RuntimeError(
                f"Commit {commit} not found in {repo.url}. "
                f"(unpushed local commit? wrong repo?)") from None
        return src

    @staticmethod
    def _local(repo: RepoConfig) -> Path:
        p = Path(repo.url).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Local repo not found: {p}")
        return p

    def _mirror(self, repo: RepoConfig) -> Path:
        mirror = self.cache_dir / f"{repo.id}.git"
        with self._lock:                         # protects parallel tasks within one process
            if repo.id in self._synced:
                return mirror
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if mirror.exists():
                git("fetch", "--prune", "--force", "origin", cwd=mirror)
            else:
                tmp = mirror.with_suffix(".git.tmp")
                if tmp.exists():                 # interrupted earlier clone
                    rmtree(tmp)
                git("clone", "--mirror", repo.url, str(tmp), cwd=self.cache_dir)
                tmp.rename(mirror)               # only visible once complete
            self._synced.add(repo.id)
        return mirror