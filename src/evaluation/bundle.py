"""Everything the graders need to know about one run. Read-only, no Docker."""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from evaluation.patch import FileDiff, parse_patch
from evaluation.trace_view import TraceView
from repository.repo_config import RepoConfig
from tasks.task import BenchmarkTask
from sandbox.test_report import TestReport, load_junit_files
from tasks.validation import baseline_dir, load_baseline

PATCHES = ("source", "test", "other")


@dataclass(frozen=True)
class EvalBundle:
    """Run folder (see runner.run_dir.RunDir) + task + repo. Aborted runs lack parts of it:
    record {} / events [] / patches None / reports None. `baseline`: validation.json of the task (see
    tasks.validation), None if the task is not validated or its baseline is stale."""
    path: Path
    task: BenchmarkTask
    repo: RepoConfig
    record: dict
    events: list[dict]
    patches: dict[str, str] | None
    baseline: dict | None = None

    @cached_property
    def trace(self) -> TraceView:
        return TraceView(self.events, self.repo)

    def report(self, name: str) -> TestReport | None:
        """JUnit report of a test run of this run (eval/<name>*.xml), None if there is none."""
        return load_junit_files(self.path / "eval", name)

    def baseline_report(self, name: str) -> TestReport | None:
        """Report kept by the task validation (e.g. base-gold), None without current baseline."""
        return load_junit_files(baseline_dir(self.task), name) if self.baseline else None

    @cached_property
    def diffs(self) -> dict[str, list[FileDiff]] | None:
        """Agent changes by area: source, test, other."""
        if self.patches is None:
            return None
        return {name: parse_patch(text) for name, text in self.patches.items()}


def find_runs(path: Path) -> list[Path]:
    """Folders of the single runs in runs/<run_id>/<task>/<repetition>/."""
    return sorted(p for p in path.glob("*/*") if p.is_dir() and p.name.isdigit())


def load_bundle(path: Path, tasks: dict[str, BenchmarkTask], repos: dict[str, RepoConfig]) -> EvalBundle:
    record_file = path / "record.json"
    record = json.loads(record_file.read_text(encoding="utf-8")) if record_file.is_file() else {}
    task_id = record.get("task_id", path.parent.name)
    if task_id not in tasks:
        raise ValueError(f"{path}: unknown task {task_id!r}")
    task = tasks[task_id]
    repo = repos[task.repo_id]
    return EvalBundle(path, task, repo, record, _read_trace(path / "trace.jsonl"),
                      _read_patches(path / "patches"), load_baseline(task, repo))


def _read_trace(file: Path) -> list[dict]:
    if not file.is_file():
        return []
    lines = [l for l in file.read_text(encoding="utf-8").split("\n") if l.strip()]
    events = []
    for i, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise                   # only the last line can be cut off (process killed)
    return events


def _read_patches(folder: Path) -> dict[str, str] | None:
    out = {}
    for name in PATCHES:
        file = folder / f"{name}.diff"
        if not file.is_file():
            return None
        with open(file, encoding="utf-8", newline="") as f:     # keep line endings
            out[name] = f.read()
    return out
