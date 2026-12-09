from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from repository.repo_config import RepoConfig
from sandbox.repo_files import RepoFiles
from tasks.task import BenchmarkTask
from sandbox.docker_manager import DockerManager
from sandbox.errors import SandboxError
from sandbox.paths import PathPolicy
from sandbox.repo_runners import RunnerCatalog

__all__ = ["Sandbox", "SandboxError", "ExecResult", "DockerManager"]   # re-exports


@dataclass
class ExecResult:
    exit_code: int
    output: str


class Sandbox:
    """Container lifecycle + command execution.
    File access lives in `self.files`, runner logic in `self.runners`."""

    def __init__(self, manager: DockerManager, repo: RepoConfig, task: BenchmarkTask,
                 host_dir: Path, git_dir: Path):
        """`host_dir` is bind-mounted; `git_dir` must lie outside it (see Workspace)."""
        self.mgr, self.repo, self.task = manager, repo, task
        self.host_dir = host_dir.resolve()
        self.git_dir = git_dir.resolve()
        if self.git_dir.is_relative_to(self.host_dir):
            raise SandboxError(f"git dir {self.git_dir} must not lie inside the mount {self.host_dir}")
        self.container_dir = f"/workspace/{repo.id}"
        self.container = None

        self.policy = PathPolicy(self.host_dir, repo.editable_paths, repo.readonly_paths,
                                 container_dir=self.container_dir)
        self.files = RepoFiles(self.policy, repo, git_dir=self.git_dir)
        self.runners = RunnerCatalog(repo, task)

    # ---------- Lifecycle ----------
    def __enter__(self) -> "Sandbox":
        self.mgr.ensure_image(self.repo.docker)
        user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else None
        self.container = self.mgr.client.containers.run(
            self.repo.docker.image,
            command="sleep infinity",
            detach=True,
            init=True,                      # PID 1 = tini: reaps orphans left behind by test runs
            volumes={str(self.host_dir): {"bind": self.container_dir, "mode": "rw"}},
            user=user,
            working_dir=self.container_dir,
            environment={"HOME": "/tmp"},   # non-root uid has no writable home
            network_mode="none",            # dependencies must be included in the image
            mem_limit="2g",
            nano_cpus=2_000_000_000,
        )
        return self

    def __exit__(self, *exc) -> None:
        if self.container:
            self.container.remove(force=True)

    # ---------- Execution (container) ----------
    def exec(self, argv: list[str], cwd: str, timeout: int) -> ExecResult:
        """Runs argv directly (no shell). `cwd` is relative to /workspace."""
        workdir = str(PurePosixPath("/workspace") / cwd)
        code, out = self.container.exec_run(
            ["timeout", "-k", "5", str(timeout), *argv], workdir=workdir)
        text = out.decode("utf-8", errors="replace")
        if code in (124, 137):                          # 137: had to be SIGKILLed after grace period
            text += f"\n[Timeout after {timeout}s]"
        return ExecResult(code, text)

    def run_tests(self, target: str = "", test: str | None = None,
                  runner_name: str | None = None) -> ExecResult:
        if target.startswith("-") or (test and test.startswith("-")):
            raise SandboxError("target and test must not start with '-'") # argument injection
        if test and not target:
            raise SandboxError("`test` requires `target` (the file containing the test)")
        rel = self.policy.rel(target) if target else None
        if rel and not self.policy.read(rel).exists():
            raise SandboxError(f"Not found: {target}")

        runner = self.runners.pick(runner_name, rel)
        argv = self.runners.build_argv(runner, rel, test)
        return self.exec(argv, runner.cwd, runner.timeout_s)

    # ---------- Evaluation ----------
    def run_evaluation(self) -> tuple[bool, str]:
        # F2P + P2P in one run
        ev = self.task.evaluation
        runner = self.runners.get(ev.test_runner)
        argv = self.runners.build_ids_argv(runner, [*ev.fail_to_pass_tests, *ev.pass_to_pass_tests])
        res = self.exec(argv, runner.cwd, runner.timeout_s)
        return res.exit_code == 0, res.output[-4000:]