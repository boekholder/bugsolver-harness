from __future__ import annotations

import fnmatch
import io
import os
import posixpath
import re
import tarfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import docker.errors

from repository.repo_config import RepoConfig
from sandbox.repo_files import RepoFiles
from tasks.task import BenchmarkTask
from sandbox.docker_manager import DockerManager
from sandbox.errors import SandboxError
from sandbox.paths import PathPolicy
from sandbox.repo_runners import RunnerCatalog
from sandbox.test_report import MAX_REPORT_BYTES, TestReport, parse_junit

__all__ = ["Sandbox", "SandboxError", "ExecResult", "DockerManager", "merge_results"]   # re-exports


@dataclass
class ExecResult:
    exit_code: int
    output: str
    report: TestReport | None = None    # None: runner has no report config
    report_xml: list[bytes] = field(default_factory=list)   # raw documents behind `report`
    note: str = ""                      # remark for the agent, e.g. target was not selectable


def merge_results(results: list[ExecResult]) -> ExecResult:
    """One result for several runner calls: first non-zero exit code, all reports. The report
    is None if any runner has no report config."""
    if len(results) == 1:
        return results[0]
    reports = [r.report for r in results]
    return ExecResult(
        exit_code=next((r.exit_code for r in results if r.exit_code != 0), 0),
        output="\n".join(r.output for r in results),
        report=None if None in reports else TestReport([c for rep in reports for c in rep.cases]),
        report_xml=[x for r in results for x in r.report_xml])


REPORT_DIR = "/tmp"                     # inside the container, outside the bind mount
_GLOB_CHARS = re.compile(r"[*?\[]")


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
    def exec(self, argv: list[str], cwd: str, timeout: int,
             env: dict[str, str] | None = None) -> ExecResult:
        """Runs argv directly (no shell). `cwd` is relative to /workspace."""
        workdir = str(PurePosixPath("/workspace") / cwd)
        code, out = self.container.exec_run(
            ["timeout", "-k", "5", str(timeout), *argv], workdir=workdir, environment=env or None)
        text = out.decode("utf-8", errors="replace")
        if code in (124, 137):                          # 137: had to be SIGKILLed after grace period
            text += f"\n[Timeout after {timeout}s]"
        return ExecResult(code, text)

    def run_tests(self, target: str = "") -> ExecResult:
        if target.startswith("-"):
            raise SandboxError("target must not start with '-'")    # argument injection
        rel = self.policy.rel(target) if target else None
        if rel and not self.policy.read(rel).exists():
            raise SandboxError(f"Not found: {target}. `target` must be an existing file or "
                               "directory; tests or test groups inside a file cannot be "
                               "selected, pass the file that contains them.")

        runner, rel, note = self.runners.resolve(rel)
        res = self._run_runner(runner, lambda rf: self.runners.build_argv(runner, rel, rf))
        res.note = note
        return res

    # ---------- Evaluation ----------
    def run_evaluation(self) -> ExecResult:
        # F2P + P2P in one run
        ev = self.task.evaluation
        return self.run_test_ids([*ev.fail_to_pass_tests, *ev.pass_to_pass_tests], ev.test_runner)

    def run_test_ids(self, ids: list[str], runner_name: str | None = None) -> ExecResult:
        """Runs the given test ids (task.yaml form). An empty list runs the whole scope."""
        runner = self.runners.get(runner_name)
        return self._run_runner(runner, lambda rf: self.runners.build_ids_argv(runner, ids, rf))

    def run_test_paths(self, rels: list[str]) -> ExecResult:
        """Runs test files or folders (repo-relative), e.g. the agent's own tests. Paths are
        assigned to runners as for run_tests; a path its runner cannot select runs that
        runner's whole scope. The results of several runners are merged."""
        groups: dict[str, tuple] = {}             # runner name -> (runner, targets | None = all)
        for rel in rels:
            runner, target, _ = self.runners.resolve(rel)
            _, targets = groups.setdefault(runner.name, (runner, []))
            if target is None:
                groups[runner.name] = (runner, None)
            elif targets is not None:
                targets.append(target)
        return merge_results([
            self._run_runner(r, lambda rf, r=r, t=t: self.runners.build_paths_argv(r, t or [], rf))
            for r, t in groups.values()])

    def run_suite(self, runner_name: str | None = None) -> ExecResult:
        """Runs the runner's whole scope, e.g. for task validation."""
        runner = self.runners.get(runner_name)
        return self._run_runner(runner, lambda rf: self.runners.build_argv(runner, None, rf))

    # ---------- Test reports (container) ----------
    def _run_runner(self, runner, build) -> ExecResult:
        """Runs a test runner; with a report config, collects and parses its JUnit report."""
        if runner.report is None:
            return self.exec(build(None), runner.cwd, runner.timeout_s)

        report_file = f"{REPORT_DIR}/junit-{uuid.uuid4().hex}.xml"
        pattern = self.runners.report_pattern(runner, report_file)
        if not runner.report.managed:            # fixed output dir: drop reports of earlier runs
            stale = list(self.read_container_files(pattern))
            if stale:
                self.exec(["rm", "-f", "--", *stale], runner.cwd, 30)
        env = self.runners.report_env(runner, report_file)
        res = self.exec(build(report_file), runner.cwd, runner.timeout_s, env=env)
        res.report_xml = list(self.read_container_files(pattern).values())
        res.report = parse_junit(res.report_xml)
        if runner.report.managed:
            self.exec(["rm", "-f", "--", report_file], runner.cwd, 30)
        return res

    def read_container_files(self, pattern: str) -> dict[str, bytes]:
        """Regular files matching an absolute container glob, read via the Docker API
        (never through the host file system). Missing paths yield an empty dict."""
        parts = PurePosixPath(pattern).parts
        for i, part in enumerate(parts):                 # base = longest glob-free prefix
            if _GLOB_CHARS.search(part):
                base = str(PurePosixPath(*parts[:i]))
                break
        else:
            base = pattern
        if base.rstrip("/") == "":
            raise SandboxError(f"Report path '{pattern}' needs a fixed directory prefix")
        try:
            stream, _ = self.container.get_archive(base)
        except docker.errors.NotFound:
            return {}
        buf = io.BytesIO()
        for chunk in stream:
            buf.write(chunk)
            if buf.tell() > 4 * MAX_REPORT_BYTES:
                break
        buf.seek(0)
        files: dict[str, bytes] = {}
        parent = posixpath.dirname(base.rstrip("/"))
        try:
            with tarfile.open(fileobj=buf) as tar:
                for m in tar:
                    full = posixpath.join(parent, m.name)
                    if m.isfile() and m.size <= MAX_REPORT_BYTES and fnmatch.fnmatchcase(full, pattern):
                        files[full] = tar.extractfile(m).read()
        except tarfile.TarError:
            pass                                          # truncated archive: keep what was read
        return files