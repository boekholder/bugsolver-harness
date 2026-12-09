from __future__ import annotations
import os, shutil, stat, subprocess, tarfile, tempfile
from pathlib import Path
from typing import Literal

from repository.repo_config import RepoConfig
from sandbox.git_util import git, AGENT_REF
from tasks.task import BenchmarkTask

KeepPolicy = Literal["never", "on_failure", "always"]


def _force_remove(func, path, _exc):
    """Windows: .git objects are read-only, so chmod and retry."""
    os.chmod(path, stat.S_IWRITE)
    func(path)

def _rmtree(path: Path) -> None:
    shutil.rmtree(path, onexc=_force_remove)   # Python >= 3.12


class Workspace:
    """
    Isolated per-task working copy. No history: only the setup state exists, so there is
    nothing to leak (no future commits, no gold fix).
    Layout:
        <root>/<repo.id>/   work tree, bind-mounted into the container
        <root>/.gitdir/     git dir, host only: commits `base` -> `setup` (tag AGENT_REF)
    The git dir sits outside the mount so container code cannot tamper with refs, config or
    hooks that the host-side git commands (file tools, patch extraction, eval) rely on.
    """

    def __init__(self, repo: RepoConfig, task: BenchmarkTask, root: Path,
                 source: Path, keep: KeepPolicy = "on_failure"):
        self.repo, self.task, self.root = repo, task, root.resolve()
        self.path = self.root / repo.id
        self.git_dir = self.root / ".gitdir"
        self.source = source
        self.keep: KeepPolicy = keep
        self.failed = False          # engine sets this to True if the task was not resolved

    # ---------- Lifecycle ----------
    def __enter__(self) -> "Workspace":
        if self.root.exists():       # leftover from a crashed run
            _rmtree(self.root)
        self.path.mkdir(parents=True)
        try:
            self._export_base_commit()
            self._init_repo()
            self._apply_setup_patch()
        except BaseException:
            self._finalize(failed=True)   # __exit__ is not called if __enter__ raises
            raise
        return self

    def __exit__(self, exc_type, *_) -> None:
        self._finalize(failed=self.failed or exc_type is not None)

    def _finalize(self, failed: bool) -> None:
        keep = self.keep == "always" or (self.keep == "on_failure" and failed)
        if keep:
            print(f"[workspace kept] {self.path}")
        elif self.root.exists():
            _rmtree(self.root)

    def _git(self, *args: str) -> str:
        return git(*args, cwd=self.path, git_dir=self.git_dir)

    # ---------- Setup steps ----------
    def _export_base_commit(self) -> None:
        """git archive: snapshot of the commit without history. """
        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "base.tar"
            r = subprocess.run(
                ["git", "-c", "core.autocrlf=false", "archive", "--format=tar",
                 "-o", str(tar_path), self.task.metadata.base_commit],
                cwd=self.source, capture_output=True)
            if r.returncode != 0:
                raise RuntimeError(f"git archive failed: {r.stderr.decode(errors='replace')}")
            with tarfile.open(tar_path, "r:") as tar:
                tar.extractall(self.path, filter="data")

    # make git commands (e.g. add, grep, ls-files) ignore custom patterns
    def _write_excludes(self) -> None:
        patterns = getattr(self.repo, "ignore_patterns",[]) # gitignore syntax: "__pycache__/", "*.pyc", ".pytest_cache/"
        if patterns:
            exclude = self.git_dir / "info" / "exclude"
            exclude.parent.mkdir(parents=True, exist_ok=True)
            exclude.write_text("\n".join(patterns) + "\n", encoding="utf-8")

    def _init_repo(self) -> None:
        self._git("init", "--quiet")
        self._git("config", "core.autocrlf", "false")
        self._git("config", "user.name", "harness")
        self._git("config", "user.email", "harness@localhost")
        self._write_excludes()
        self._git("add", "-A")
        self._git("commit", "--quiet", "-m", "base")

    def _apply_setup_patch(self) -> None:
        self._git("apply", str(self.task.patches.setup_patch))
        self._git("add", "-A")
        self._git("commit", "--quiet", "--allow-empty", "-m", "setup state")
        self._git("tag", AGENT_REF)

    def get_agent_patch(self) -> str:
        self._git("add", "-A")
        return self._git("diff", "--cached", AGENT_REF)

    def apply_eval_tests(self) -> None:
        for p in self.repo.test_paths:
            # restore (unlike `checkout <ref> -- p`) also drops files the agent added and that
            # get_agent_patch() staged; clean then removes the remaining untracked ones
            self._git("restore", f"--source={AGENT_REF}", "--staged", "--worktree", "--", p)
            self._git("clean", "-fdq", "--", p)
        self._git("apply", str(self.task.patches.test_patch))