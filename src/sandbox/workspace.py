from __future__ import annotations
import os, shutil, stat, subprocess, tarfile, tempfile
from dataclasses import dataclass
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


def _spec(path: str, exclude: bool = False) -> str:
    """Repo-relative literal pathspec (no globbing, independent of cwd)."""
    return f":({'exclude,' if exclude else ''}top,literal){path.strip('/')}"


@dataclass
class AgentPatches:
    """The agent's changes against the setup state, split by repo area (binary-safe diffs).
    source: source_paths (minus test_paths), what gets evaluated
    test:   test_paths, the agent's own tests, for analysis only
    other:  everything else; should be empty, since the tools only write editable paths, so
            content here was written by code run in the container (e.g. a root conftest.py)"""
    source: str
    test: str
    other: str

    def as_record(self) -> dict[str, str]:
        return {"source_patch": self.source, "test_patch": self.test, "other_patch": self.other}


class Workspace:
    """
    Isolated per-task working copy. No history: only the setup state exists, so there is
    nothing to leak (no future commits, no gold fix).
    Layout:
        <root>/<repo.id>/   work tree, bind-mounted into the container
        <root>/.gitdir/     git dir, host only: commits `base` -> `setup` (tag AGENT_REF)
        <root>/patches/     patches applied by the harness (host only)
    The git dir sits outside the mount so container code cannot tamper with refs, config or
    hooks that the host-side git commands (file tools, patch extraction, eval) rely on.

    The engine uses two per task: one the agent works in (-> get_agent_patches), and a fresh
    one for evaluation (setup state + agent source patch + task test patch), so nothing else
    the agent or its test runs left behind can influence the result.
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

    # ---------- Agent workspace ----------
    def get_agent_patches(self) -> AgentPatches:
        self._git("add", "-A")
        tests = list(self.repo.test_paths)
        not_tests = [_spec(t, exclude=True) for t in tests]
        # no source_paths configured: everything outside the tests counts as source
        sources = [_spec(s) for s in self.repo.source_paths] or [":(top)"]   # not ':(top).'

        def diff(*specs: str) -> str:
            return self._git("diff", "--cached", "--binary", AGENT_REF, "--", *specs)

        return AgentPatches(
            source=diff(*sources, *not_tests),
            test=diff(*[_spec(t) for t in tests]) if tests else "",
            other=diff(":(top)", *[_spec(s, exclude=True) for s in self.repo.source_paths],
                       *not_tests) if self.repo.source_paths else "",
        )

    # ---------- Eval workspace ----------
    def apply_patch(self, patch: str, name: str) -> None:
        """Applies a patch given as text; it is kept in <root>/patches/ for inspection."""
        if not patch.strip():
            return                                          # git apply rejects empty input
        f = self.root / "patches" / f"{name}.patch"
        f.parent.mkdir(exist_ok=True)
        f.write_text(patch, encoding="utf-8", newline="")
        self._git("apply", "--binary", str(f))

    def apply_task_tests(self) -> None:
        self._git("apply", str(self.task.patches.test_patch))