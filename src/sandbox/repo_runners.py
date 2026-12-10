from __future__ import annotations

import posixpath
import shlex
from pathlib import PurePosixPath

from sandbox.errors import SandboxError
from sandbox.paths import is_under


def _expand(template: str, value: str, test: str | None = None) -> str:
    stem = PurePosixPath(value).stem
    out = template.replace("{target}", value).replace("{stem}", stem)
    return out.replace("{test}", test) if test is not None else out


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

    def pick(self, name: str | None, rel_target: str | None):
        """Explicit name wins; otherwise the default if it covers the target, else any that does."""
        if name:
            return self.get(name)
        if not rel_target:
            return self.default
        covering = [r for r in self.repo.test_runners if is_under(rel_target, (r.scope,))]
        if not covering:
            scopes = ", ".join(f"{r.name}={r.scope}" for r in self.repo.test_runners)
            raise SandboxError(f"No test runner covers '{rel_target}'. Scopes: {scopes}")
        return self.default if self.default in covering else covering[0]

    def describe(self) -> str:
        default = self.default.name
        rows = []
        for r in self.repo.test_runners:
            mark = " (default)" if r.name == default else ""
            targets = "target allowed" if r.target_args else "always runs full scope"
            desc = getattr(r, "description", "") or ""
            single = "single test allowed" if getattr(r, "test_args", None) else "no single tests"
            rows.append(f"- {r.name}{mark} [scope: {r.scope}; {targets}; {single}]: {desc}")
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

    def build_argv(self, runner, rel_target: str | None = None, test: str | None = None,
                   report_file: str | None = None) -> list[str]:
        argv = _command(runner, report_file)
        if not rel_target:
            return argv
        if not runner.target_args:
            raise SandboxError(f"Runner '{runner.name}' always runs its full scope; call without target")
        if not is_under(rel_target, (runner.scope,)):
            raise SandboxError(f"Runner '{runner.name}' only covers '{runner.scope}'")

        arg = posixpath.relpath(rel_target, self.cwd_in_repo(runner))
        if test:
            templates = getattr(runner, "test_args", None)
            if not templates:
                raise SandboxError(f"Runner '{runner.name}' cannot run a single test; omit `test`")
            return argv + [_expand(t, arg, test) for t in templates]
        return argv + [_expand(t, arg) for t in runner.target_args]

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