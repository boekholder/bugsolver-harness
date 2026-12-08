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
class TestRunnerConfig:
    name: str
    description: str
    command: list[str]
    target_args: list[str] | None
    test_args: list[str] | None
    timeout_s: int
    cwd: str
    scope: str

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
    task_registry: str | None = None

    @property
    def default_runner(self) -> TestRunnerConfig:
        return self.test_runners[0]

def load_repos(path: str | Path, selected_repos: Collection[str] | None = None) -> dict[str, RepoConfig]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    selected = set(selected_repos) if selected_repos else None
    repos = {}
    for r in data["repositories"]:

        r = dict(r)
        r["docker"] = DockerConfig(**r["docker"])
        r["test_runners"] = tuple(TestRunnerConfig(**t) for t in r.get("test_runners", []))
        for k in ("source_paths", "test_paths", "editable_paths", "readonly_paths", "ignore_patterns"):
            r[k] = tuple(r.get(k) or ())

        if not selected or r["id"] in selected_repos:
            repos[r["id"]] = RepoConfig(**r)

    return repos