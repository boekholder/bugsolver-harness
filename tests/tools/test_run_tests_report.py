"""run_tests / run_evaluation with a JUnit report config (exec and container reads faked)."""
from __future__ import annotations

import io
import tarfile
from types import SimpleNamespace

import pytest

from sandbox.docker_sandbox import SandboxError
from tools.tools import build_tools

REPO_ID = "demo"                    # see conftest

XML = (b"<testsuites><testsuite>"
       b"<testcase classname='tests.test_app' name='test_add'/>"
       b"<testcase classname='tests.test_app' name='test_sub'><failure message='assert 1 == 2'/></testcase>"
       b"</testsuite></testsuites>")


class FakeFiles:
    """Stands in for `Sandbox.read_container_files`: records patterns, returns given files."""
    def __init__(self, files: dict[str, bytes] | None = None):
        self.files, self.patterns = files or {}, []

    def __call__(self, pattern: str) -> dict[str, bytes]:
        self.patterns.append(pattern)
        return dict(self.files)


def run_tool(sb, **args) -> str:
    return {t.name: t for t in build_tools(sb)}["run_tests"].invoke(args)


class TestManagedReport:
    @pytest.fixture
    def sb(self, junit_sandbox):
        sb = junit_sandbox(env={"OUT": "{report}"})
        sb.read_container_files = FakeFiles({"/tmp/junit-x.xml": XML})
        return sb

    def test_argv_env_and_pattern(self, sb):
        run_tool(sb, target="tests/test_app.py")
        (argv, cwd, _), cleanup = sb.exec.calls[0], sb.exec.calls[1]
        report = argv[1].removeprefix("--junit=")
        assert argv == ["run-tests", f"--junit={report}", "tests/test_app.py"]   # report args before target
        assert report.startswith("/tmp/junit-") and report.endswith(".xml")
        assert sb.exec.envs[0] == {"OUT": report}
        assert sb.read_container_files.patterns == [report]          # outside the workspace mount
        assert cleanup[0] == ["rm", "-f", "--", report] and cwd == REPO_ID

    def test_report_file_is_fresh_per_run(self, sb):
        run_tool(sb)
        run_tool(sb)
        assert sb.read_container_files.patterns[0] != sb.read_container_files.patterns[1]

    def test_structured_output(self, sb):
        out = run_tool(sb)
        assert out.splitlines() == ["exit_code=1 | 1 passed, 1 failed, 0 errors, 0 skipped",
                                    "FAILED tests.test_app::test_sub", "  assert 1 == 2"]

    def test_missing_report_falls_back_to_raw(self, sb):
        sb.read_container_files.files = {}
        assert run_tool(sb) == "exit_code=1 (no test report produced)\nraw test output"

    def test_evaluation(self, junit_sandbox):
        ev = SimpleNamespace(test_runner="junit", fail_to_pass_tests=["tests/test_app.py::test_sub"],
                             pass_to_pass_tests=["tests/test_app.py::test_add"])
        sb = junit_sandbox(SimpleNamespace(test_runner=None, evaluation=ev))
        sb.read_container_files = FakeFiles({"/tmp/r.xml": XML})
        res = sb.run_evaluation()
        argv = sb.exec.calls[0][0]
        assert argv[0] == "run-tests" and argv[1].startswith("--junit=/tmp/junit-")
        assert argv[2:] == ["tests/test_app.py::test_sub", "tests/test_app.py::test_add"]
        assert {c.id: c.status for c in res.report.cases} == {
            "tests.test_app::test_add": "passed", "tests.test_app::test_sub": "failed"}


class TestFixedOutputDir:
    def test_stale_reports_are_removed_before_run(self, junit_sandbox):
        sb = junit_sandbox(args=[], path="target/reports/TEST-*.xml")
        old = f"/workspace/{REPO_ID}/target/reports/TEST-old.xml"
        sb.read_container_files = FakeFiles({old: XML})
        run_tool(sb)
        pattern = f"/workspace/{REPO_ID}/target/reports/TEST-*.xml"
        assert sb.read_container_files.patterns == [pattern, pattern]
        assert [c[0] for c in sb.exec.calls] == [["rm", "-f", "--", old], ["run-tests"]]


# ---------- read_container_files (tar from the Docker API faked) ----------
def tar_of(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in entries.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeContainer:
    def __init__(self, archives: dict[str, bytes]):
        self.archives, self.requested = archives, []

    def get_archive(self, path):
        import docker.errors
        self.requested.append(path)
        if path not in self.archives:
            raise docker.errors.NotFound("missing")
        data = self.archives[path]
        return iter([data[:100], data[100:]]), {}


class TestReadContainerFiles:
    def test_single_file(self, sandbox):
        sandbox.container = FakeContainer({"/tmp/junit-1.xml": tar_of({"junit-1.xml": XML})})
        assert sandbox.read_container_files("/tmp/junit-1.xml") == {"/tmp/junit-1.xml": XML}

    def test_glob_reads_base_dir_and_filters(self, sandbox):
        base = "/workspace/demo/target/reports"
        sandbox.container = FakeContainer({base: tar_of({
            "reports/TEST-a.xml": b"a", "reports/TEST-b.xml": b"b", "reports/other.txt": b"c"})})
        files = sandbox.read_container_files(base + "/TEST-*.xml")
        assert sandbox.container.requested == [base]
        assert files == {base + "/TEST-a.xml": b"a", base + "/TEST-b.xml": b"b"}

    def test_missing_path(self, sandbox):
        sandbox.container = FakeContainer({})
        assert sandbox.read_container_files("/tmp/junit-404.xml") == {}

    def test_rejects_root_glob(self, sandbox):
        with pytest.raises(SandboxError):
            sandbox.read_container_files("/*.xml")
