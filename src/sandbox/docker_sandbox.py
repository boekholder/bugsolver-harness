from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import docker
import docker.errors

from repository.repo_config import DockerConfig, RepoConfig
from tasks.task import BenchmarkTask
from sandbox.git_util import git, AGENT_REF

class SandboxError(Exception):
    pass


class DockerManager:
    """Thin wrapper around the Docker client: building and caching images."""

    def __init__(self, project_root: Path):
        self.client = docker.from_env()
        self.root = project_root

    def ensure_image(self, cfg: DockerConfig) -> None:
        try:
            self.client.images.get(cfg.image)
            return
        except docker.errors.ImageNotFound:
            pass
        context = self.root / cfg.context
        dockerfile = (self.root / cfg.dockerfile).relative_to(context)
        self.client.images.build(path=str(context), dockerfile=dockerfile.as_posix(),
                                 tag=cfg.image, rm=True)

# TODO: add parent task class
def prepare_workspace(repo: RepoConfig, task: BenchmarkTask, run_dir: Path) -> Path:
    """Clones the repo in isolation for a task and checks out buggy state."""
    run_dir.mkdir(parents=True, exist_ok=True)
    host_dir = run_dir / repo.id
    # TODO: maybe add clone depth
    git("-c", "core.autocrlf=false", "clone", repo.url, str(host_dir), cwd=run_dir)
    git("config", "core.autocrlf", "false", cwd=host_dir)
    git("checkout", "--quiet", task.metadata.base_commit, cwd=host_dir)
    return host_dir


@dataclass
class ExecResult:
    exit_code: int
    output: str


class Sandbox:
    def __init__(self, manager: DockerManager, repo: RepoConfig, task: BenchmarkTask, host_dir: Path):
        self.mgr, self.repo, self.task = manager, repo, task
        self.host_dir = host_dir.resolve()
        self.container_dir = f"/workspace/{repo.id}"
        self.container = None

    # ---------- Lifecycle ----------
    def __enter__(self) -> "Sandbox":
        self.mgr.ensure_image(self.repo.docker)
        # TODO: check user handling
        # override user for unix like systems
        user = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else None
        self.container = self.mgr.client.containers.run(
            self.repo.docker.image,
            command="sleep infinity",
            detach=True,
            volumes={str(self.host_dir): {"bind": self.container_dir, "mode": "rw"}},
            user=user,
            working_dir=self.container_dir,
            network_mode="none",          # Dependencies must be included in the image
            mem_limit="2g",
            nano_cpus=2_000_000_000,
        )
        return self

    def __exit__(self, *exc) -> None:
        if self.container:
            self.container.remove(force=True)

    # ---------- Path policy ----------
    def _rel(self, path: str) -> str:
        p = (self.host_dir / path).resolve()
        try:
            return p.relative_to(self.host_dir).as_posix()
        except ValueError:
            raise SandboxError(f"Path outside the repository: {path}")

    @staticmethod
    def _under(rel: str, roots: tuple[str, ...]) -> bool:
        return any(rel == r or rel.startswith(r.rstrip("/") + "/") for r in roots)

    def resolve_read(self, path: str) -> Path:
        rel = self._rel(path)
        r = self.repo
        if rel != "." and not self._under(rel, r.source_paths + r.test_paths + r.editable_paths):
            raise SandboxError(f"Reading not permitted: {path}")
        return self.host_dir / rel

    def resolve_write(self, path: str) -> Path:
        rel = self._rel(path)
        r = self.repo
        if self._under(rel, r.readonly_paths) or not self._under(rel, r.editable_paths):
            raise SandboxError(f"Writing not permitted: {path}")
        return self.host_dir / rel

    # ---------- File operations (Host) ----------
    def read_file(self, path: str) -> str:
        p = self.resolve_read(path)
        if not p.is_file():
            raise SandboxError(f"Not a file: {path}")
        with open(p, encoding="utf-8", newline="") as f:
            return f.read()

    def write_file(self, path: str, content: str) -> None:
        p = self.resolve_write(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content)

    # TODO: add skipping of invisible files, cached data etc
    def list_dir(self, path: str = ".") -> str:
        p = self.resolve_read(path)
        if not p.is_dir():
            raise SandboxError(f"Not a directory: {path}")
        entries = sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name))
        return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries
                         if e.name not in {".git", "__pycache__", ".pytest_cache"})

    def grep(self, pattern: str, path: str = ".", limit: int = 50) -> str:
        rx = re.compile(pattern)
        roots = [path] if path != "." else [*self.repo.source_paths, *self.repo.test_paths]
        hits: list[str] = []
        for root in roots:
            base = self.resolve_read(root)
            files = [base] if base.is_file() else sorted(base.rglob("*"))
            for f in files:
                if not f.is_file():
                    continue
                try:
                    lines = f.read_text(encoding="utf-8").splitlines()
                except UnicodeDecodeError:
                    continue
                for i, line in enumerate(lines, 1):
                    if rx.search(line):
                        rel = f.relative_to(self.host_dir).as_posix()
                        hits.append(f"{rel}:{i}: {line.strip()[:200]}")
                        if len(hits) >= limit:
                            return "\n".join(hits) + f"\n... (shortened to {limit} results)"
        return "\n".join(hits) or "No results."

    # ---------- Execution (Container) ----------
    def exec(self, command: str, cwd: str, timeout: int) -> ExecResult:
        workdir = str(PurePosixPath("/workspace") / cwd)
        code, out = self.container.exec_run(
            ["timeout", str(timeout), "sh", "-c", command], workdir=workdir)
        text = out.decode("utf-8", errors="replace")
        if code == 124:
            text += f"\n[Timeout after {timeout}s]"
        return ExecResult(code, text)

    def _test_runner(self, name: str | None):
        if name is None:
            return self.repo.default_runner
        return {r.name: r for r in self.repo.test_runners}[name]

    def run_tests(self, target: str = "", runner_name: str | None = None) -> ExecResult:
        runner = self._test_runner(runner_name)
        if target:
            self.resolve_read(target)
        cmd = f"{runner.command} {shlex.quote(target)}".strip()
        return self.exec(cmd, runner.cwd, runner.timeout_s)

    def get_patch(self) -> str:
        git("add", "-A", cwd=self.host_dir)
        return git("diff", "--cached", AGENT_REF, cwd=self.host_dir)   # agent changes only

    def evaluate(self) -> tuple[bool, str]:
        # 1. discard agent edits to tests
        for p in self.repo.test_paths:
            git("checkout", AGENT_REF, "--", p, cwd=self.host_dir)
            git("clean", "-fdq", "--", p, cwd=self.host_dir)
        # 2. apply evaluation tests
        git("apply", str(self.task.patches.test_patch), cwd=self.host_dir)
        # 3. run F2P + P2P in one go (test ids bypass path validation on purpose)
        ev = self.task.evaluation
        runner = self._test_runner(ev.test_runner)
        ids = " ".join(shlex.quote(t) for t in [*ev.fail_to_pass_tests, *ev.pass_to_pass_tests])
        res = self.exec(f"{runner.command} {ids}".strip(), runner.cwd, runner.timeout_s)
        return res.exit_code == 0, res.output[-4000:]