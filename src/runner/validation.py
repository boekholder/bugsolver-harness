"""Task validation, Docker part: runs the baseline test runs of a task once and stores them in
<task_dir>/baseline/ (layout and staleness: tasks.validation)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from repository.repo_config import RepoConfig
from runner.run_dir import write_test_run
from sandbox.docker_sandbox import DockerManager, ExecResult, Sandbox
from sandbox.repo_source import RepoSource
from sandbox.workspace import KeepPolicy, Workspace
from sandbox.workspace_util import rmtree
from tasks.task import BenchmarkTask
from tasks.validation import RESULT_FILE, RUNS, baseline_dir, check, fingerprint, load_baseline

ALWAYS_KEPT = ("base-bug", "base-gold")      # reports kept for valid tasks too


class TaskValidator:
    def __init__(self, repos: dict[str, RepoConfig], project_root: Path, keep: KeepPolicy = "never"):
        self.repos = repos
        self.docker = DockerManager(project_root)
        self.sources = RepoSource(project_root / ".cache" / "repos")
        self.work_root = project_root / ".cache" / "validation"
        self.keep: KeepPolicy = keep

    def cached(self, task: BenchmarkTask) -> dict | None:
        """Stored result if the task is valid and its baseline is current."""
        return load_baseline(task, self.repos[task.repo_id])

    def validate(self, task: BenchmarkTask) -> dict:
        """Runs the baseline, stores it and returns the content of validation.json."""
        repo = self.repos[task.repo_id]
        runs = self._run_baseline(task, repo)
        ev = task.evaluation
        v = check(runs, len(ev.fail_to_pass_tests), len(ev.pass_to_pass_tests))
        result = {"task_id": task.id, "ok": v.ok,
                  "validated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "errors": v.errors, "warnings": v.warnings, "counts": v.counts,
                  "fail_to_pass_ids": v.f2p_ids, "pass_to_pass_ids": v.p2p_ids,
                  "inputs": fingerprint(task, repo)}

        folder = baseline_dir(task)
        if folder.exists():
            rmtree(folder)                  # holds only files written here
        folder.mkdir(parents=True)
        for name, run in runs.items():
            if not v.ok:                    # everything, to find the cause
                write_test_run(folder, name, run)
            elif name in ALWAYS_KEPT:
                write_test_run(folder, name, run, log=False)
        (folder / RESULT_FILE).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result

    def _run_baseline(self, task: BenchmarkTask, repo: RepoConfig) -> dict[str, ExecResult]:
        source = self.sources.resolve(repo, task.metadata.base_commit)
        ev = task.evaluation
        root = self.work_root / task.id
        runs: dict[str, ExecResult] = {}
        with Workspace(repo, task, root / "base-bug", source, keep=self.keep) as ws:
            ws.apply_task_tests()
            with Sandbox(self.docker, repo, task, ws.path, ws.git_dir) as sb:
                runs["base-bug"] = sb.run_suite(ev.test_runner)
        with Workspace(repo, task, root / "base-gold", source, keep=self.keep) as ws:
            ws.apply_gold()
            ws.apply_task_tests()
            with Sandbox(self.docker, repo, task, ws.path, ws.git_dir) as sb:
                runs["base-gold"] = sb.run_suite(ev.test_runner)
                if ev.fail_to_pass_tests:       # an empty selection would run everything
                    runs["select-f2p"] = sb.run_test_ids(list(ev.fail_to_pass_tests), ev.test_runner)
                if ev.pass_to_pass_tests:
                    runs["select-p2p"] = sb.run_test_ids(list(ev.pass_to_pass_tests), ev.test_runner)
        assert set(runs) <= set(RUNS)
        return runs
