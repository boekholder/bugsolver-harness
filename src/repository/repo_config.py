from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Collection

import yaml

@dataclass(frozen=True)
class DockerConfig:
    dockerfile: str
    context: str
    image: str
    compose_file: str | None = None

@dataclass(frozen=True)
class ReportConfig:
    """Machine-readable test report written by a runner (only JUnit XML for now).
    `{report}` in `args`, `env` values, `path` and the runner `command` expands to a fresh,
    harness-managed file outside the workspace. `path` may instead be a glob relative to the
    runner cwd (or absolute) for tools with a fixed output dir, e.g. Maven Surefire."""
    format: str = "junit"
    args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    path: str = "{report}"

    @staticmethod
    def from_dict(d: dict) -> "ReportConfig":
        d = dict(d)
        if d.get("format", "junit") != "junit":
            raise ValueError(f"Unsupported report format: {d['format']!r}")
        d["args"] = tuple(d.get("args") or ())
        d["env"] = tuple((d.get("env") or {}).items())
        return ReportConfig(**d)

    @property
    def managed(self) -> bool:
        """True if the harness picks the file location (no stale reports possible)."""
        return "{report}" in self.path


@dataclass(frozen=True)
class TestRunnerConfig:
    __test__ = False                # not a pytest test class
    name: str
    description: str
    command: list[str]
    target_args: list[str] | None
    timeout_s: int
    cwd: str
    scope: str
    report: ReportConfig | None = None

@dataclass(frozen=True)
class RepoConfig:
    id: str
    url: str
    default_branch: str
    docker: DockerConfig
    test_runners: tuple[TestRunnerConfig, ...]
    submodules: bool = False
    source_paths: tuple[str, ...] = ()
    test_paths: tuple[str, ...] = ()
    editable_paths: tuple[str, ...] = ()
    readonly_paths: tuple[str, ...] = ()
    ignore_patterns: tuple[str, ...] = ()
    dependency_files: tuple[str, ...] = ()      # checked by `no_new_dependencies`; empty: not evaluated
    task_registry: str | None = None

    @property
    def default_runner(self) -> TestRunnerConfig:
        return self.test_runners[0]

def _runner(t: dict) -> TestRunnerConfig:
    t = dict(t)
    if t.get("report"):
        t["report"] = ReportConfig.from_dict(t["report"])
    return TestRunnerConfig(**t)


def load_repos(path: str | Path, selected_repos: Collection[str] | None = None) -> dict[str, RepoConfig]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    selected = set(selected_repos) if selected_repos else None
    repos = {}
    for r in data["repositories"]:

        r = dict(r)
        r["docker"] = DockerConfig(**r["docker"])
        r["test_runners"] = tuple(_runner(t) for t in r.get("test_runners", []))
        for k in ("source_paths", "test_paths", "editable_paths", "readonly_paths", "ignore_patterns",
                  "dependency_files"):
            r[k] = tuple(r.get(k) or ())

        if not selected or r["id"] in selected_repos:
            repos[r["id"]] = RepoConfig(**r)

    return repos