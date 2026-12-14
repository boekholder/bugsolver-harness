from __future__ import annotations

import posixpath
import shlex
from pathlib import PurePosixPath

from repository.repo_config import TestRunnerConfig
from sandbox.errors import SandboxError
from sandbox.paths import is_under


def _expand(template: str, value: str) -> str:
    return template.replace("{target}", value).replace("{stem}", PurePosixPath(value).stem)


def _covers(runner, rel: str) -> bool:
    return runner.scope in ("", ".") or is_under(rel, (runner.scope,))


def _command(runner, report_file: str | None = None) -> list[str]:
    """Base command; with a report file, `{report}` is expanded and the report args follow."""
    cmd = runner.command
    argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)   # accepts old string form
    report = getattr(runner, "report", None)
    if report is None or report_file is None:
        return argv
    return [a.replace("{report}", report_file) for a in [*argv, *report.args]]


class RunnerCatalog:
    """Selection and argv construction for the repo's test runners. Pure logic, no Docker."""

    def __init__(self, repo, task):
        self.repo, self.task = repo, task

    # ---------- lookup ----------
    def names(self) -> list[str]:
        return [r.name for r in self.repo.test_runners]

    @property
    def default(self):
        hint = getattr(self.task, "test_runner", None)        # only a default, agent may override
        return self.get(hint) if hint in self.names() else self.repo.default_runner

    def get(self, name: str | None = None):
        if name is None:
            return self.default
        for r in self.repo.test_runners:
            if r.name == name:
                return r
        raise SandboxError(f"Unknown runner: {name!r}. Available: {', '.join(self.names())}")

    def resolve(self, rel_target: str | None) -> tuple[TestRunnerConfig, str | None, str]:
        """(runner, target, note) for the path an agent wants tested. target None: full scope.
        Which paths hold tests is declared by the runner scopes. A path no runner can select
        (e.g. a source file) falls back to a full run; the note tells the agent."""
        if not rel_target or rel_target == ".":
            return self.default, None, ""
        covering = [r for r in self.repo.test_runners if _covers(r, rel_target)]
        covering.sort(key=lambda r: r is not self.default)          # stable: default first
        for r in covering:
            if r.target_args:
                return r, rel_target, ""
        if covering:
            r, reason = covering[0], "cannot be run separately"
        else:
            r, reason = self.default, "is not a test location"
        return r, None, f"Note: '{rel_target}' {reason}; ran all tests in '{r.scope}' instead."

    def describe(self) -> str:
        """Test locations, for the tool description."""
        rows = []
        for r in self.repo.test_runners:
            mark = " (default)" if r is self.default else ""
            full = "" if r.target_args else " [always runs completely]"
            rows.append(f"- {r.scope}{mark}: {r.description}{full}")
        return "\n".join(rows)

    # ---------- report ----------
    @staticmethod
    def report_env(runner, report_file: str) -> dict[str, str]:
        report = getattr(runner, "report", None)
        if report is None:
            return {}
        return {k: str(v).replace("{report}", report_file) for k, v in report.env}

    def report_pattern(self, runner, report_file: str, container_root: str = "/workspace") -> str | None:
        """Absolute container path (or glob) of the report file(s); None without report."""
        report = getattr(runner, "report", None)
        if report is None:
            return None
        path = report.path.replace("{report}", report_file)
        return path if path.startswith("/") else posixpath.join(container_root, runner.cwd, path)

    # ---------- argv ----------
    def cwd_in_repo(self, runner) -> str:
        """Runner cwd is relative to /workspace and starts with the repo id."""
        try:
            return PurePosixPath(runner.cwd).relative_to(self.repo.id).as_posix()
        except ValueError:
            raise SandboxError(f"Runner '{runner.name}': cwd '{runner.cwd}' is outside repo '{self.repo.id}'")

    def build_argv(self, runner, rel_target: str | None = None,
                   report_file: str | None = None) -> list[str]:
        return self.build_paths_argv(runner, [rel_target] if rel_target else [], report_file)

    def build_paths_argv(self, runner, rel_targets: list[str],
                         report_file: str | None = None) -> list[str]:
        """Repo-relative targets the runner can select (see resolve); none: whole scope."""
        argv = _command(runner, report_file)
        for rel in rel_targets:
            arg = posixpath.relpath(rel, self.cwd_in_repo(runner))
            argv += [_expand(t, arg) for t in runner.target_args]
        return argv

    def build_ids_argv(self, runner, test_ids: list[str], report_file: str | None = None) -> list[str]:
        """For evaluation: test ids come from the task and are passed through the same template.
        (Runners that need a combined form, e.g. Maven's -Dtest=A,B, need an extra config field.)"""
        argv = _command(runner, report_file)
        if not test_ids:
            return argv
        template = runner.target_args or ["{target}"]
        for tid in test_ids:
            argv += [_expand(t, tid) for t in template]
        return argv