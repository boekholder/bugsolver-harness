"""Shared fixtures: a real Sandbox over a temporary git workspace, without Docker.

`Sandbox.__init__` only wires up PathPolicy, RepoFiles and RunnerCatalog; Docker is touched
in `__enter__` and `exec`. The fixture never enters the sandbox and replaces `exec` with a
recorder, so everything except the container call itself runs for real."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from repository.repo_config import DockerConfig, RepoConfig, ReportConfig, TestRunnerConfig
from sandbox.docker_sandbox import ExecResult, Sandbox
from sandbox.git_util import git

REPO_ID = "demo"

FILES = {
    "src/app.py": "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n",
    "src/util/helpers.txt": "alpha\nBeta\ngamma\n",
    "tests/test_app.py": "def test_add():\n    assert True\n",
    "docs/readme.md": "readonly docs\n",
    "secret/key.txt": "not visible to the agent\n",
    "build/out.txt": "ignored build output\n",
    ".gitignore": "build/\n",
}


def make_repo(**overrides) -> RepoConfig:
    runner = TestRunnerConfig(
        name="unit", description="unit tests", command=["run-tests", "-q"],
        target_args=["{target}"], test_args=["{target}::{test}"],
        timeout_s=30, cwd=REPO_ID, scope="tests",
    )
    full = TestRunnerConfig(
        name="all", description="whole suite", command=["run-all"],
        target_args=None, test_args=None, timeout_s=30, cwd=REPO_ID, scope=".",
    )
    cfg = dict(
        id=REPO_ID, url="", default_branch="main",
        docker=DockerConfig(dockerfile="Dockerfile", context=".", image="demo:test"),
        test_runners=(runner, full),
        source_paths=("src",), test_paths=("tests",),
        editable_paths=("src", "tests"), readonly_paths=("docs",),
    )
    cfg.update(overrides)
    return RepoConfig(**cfg)


@dataclass
class FakeExec:
    """Stands in for `Sandbox.exec`: records calls, returns a configurable result."""
    result: ExecResult = field(default_factory=lambda: ExecResult(0, "1 passed"))
    calls: list[tuple[list[str], str, int]] = field(default_factory=list)
    envs: list[dict | None] = field(default_factory=list)

    def __call__(self, argv: list[str], cwd: str, timeout: int, env: dict | None = None) -> ExecResult:
        self.calls.append((argv, cwd, timeout))
        self.envs.append(env)
        return ExecResult(self.result.exit_code, self.result.output)   # fresh: report is set later


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Work tree + separate git dir (outside the work tree, as in Workspace)."""
    host, git_dir = tmp_path / "repo", tmp_path / "git"
    host.mkdir()
    for rel, content in FILES.items():
        p = host / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())             # bytes: no newline translation on Windows
    git("init", "-q", cwd=host, git_dir=git_dir)
    return host, git_dir


def junit_runner(**report) -> TestRunnerConfig:
    """Runner with a JUnit report config (defaults: harness-managed report file)."""
    return TestRunnerConfig(
        name="junit", description="unit tests with report", command=["run-tests"],
        target_args=["{target}"], test_args=None, timeout_s=30, cwd=REPO_ID, scope="tests",
        report=ReportConfig.from_dict({"args": ["--junit={report}"], **report}),
    )


@pytest.fixture
def junit_sandbox(workspace):
    """Factory: sandbox whose only runner writes a JUnit report (`report` overrides its config)."""
    def make(task=None, **report) -> Sandbox:
        host, git_dir = workspace
        sb = Sandbox(manager=None, repo=make_repo(test_runners=(junit_runner(**report),)),
                     task=task or SimpleNamespace(test_runner=None), host_dir=host, git_dir=git_dir)
        sb.exec = FakeExec(ExecResult(1, "raw test output"))
        return sb
    return make


@pytest.fixture
def sandbox(workspace) -> Sandbox:
    host, git_dir = workspace
    sb = Sandbox(manager=None, repo=make_repo(), task=SimpleNamespace(test_runner=None),
                 host_dir=host, git_dir=git_dir)
    sb.exec = FakeExec()
    return sb
