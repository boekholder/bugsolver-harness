"""Sandbox.run_test_paths (the agent's own tests in the repro runs) and stored reports."""
from __future__ import annotations

from sandbox.docker_sandbox import ExecResult, merge_results
from sandbox.test_report import load_junit_files, parse_junit


def xml(**cases: str) -> bytes:
    body = "".join(f"<testcase classname='t' name='{n}'>{'' if s == 'passed' else f'<{s}/>'}</testcase>"
                   for n, s in cases.items())
    return f"<testsuite>{body}</testsuite>".encode()


def result(code: int, **cases: str) -> ExecResult:
    doc = xml(**cases)
    return ExecResult(code, f"out{code}", parse_junit([doc]), [doc])


class TestRunTestPaths:
    def test_one_runner_selects_all_files(self, sandbox):
        sandbox.run_test_paths(["tests/test_app.py", "tests/sub"])
        assert [argv for argv, _, _ in sandbox.exec.calls] == [
            ["run-tests", "-q", "tests/test_app.py", "tests/sub"]]

    def test_unselectable_path_runs_whole_scope_of_its_runner(self, sandbox):
        # docs/ lies only in the scope of "all", which cannot select single paths
        sandbox.run_test_paths(["tests/test_app.py", "docs/readme.md"])
        assert [argv for argv, _, _ in sandbox.exec.calls] == [
            ["run-tests", "-q", "tests/test_app.py"], ["run-all"]]

    def test_whole_scope_wins_within_a_runner(self, sandbox):
        sandbox.run_test_paths(["tests/test_app.py", "."])
        assert [argv for argv, _, _ in sandbox.exec.calls] == [["run-tests", "-q"]]

    def test_with_report(self, junit_sandbox):
        sb = junit_sandbox()
        sb.read_container_files = lambda pattern: {pattern: xml(a="failure")}
        res = sb.run_test_paths(["tests/test_app.py"])
        assert res.exit_code == 1 and {c.id: c.status for c in res.report.cases} == {"t::a": "failed"}


class TestMergeResults:
    def test_single_result_unchanged(self):
        r = result(1, a="failure")
        assert merge_results([r]) is r

    def test_merges_reports_and_first_failure(self):
        m = merge_results([result(0, a="passed"), result(2, b="error"), result(1, c="failure")])
        assert m.exit_code == 2 and m.output == "out0\nout2\nout1"
        assert [c.id for c in m.report.cases] == ["t::a", "t::b", "t::c"]
        assert len(m.report_xml) == 3

    def test_runner_without_report(self):
        assert merge_results([result(0, a="passed"), ExecResult(0, "raw")]).report is None


class TestLoadJunitFiles:
    def test_single_and_numbered_files(self, tmp_path):
        assert load_junit_files(tmp_path, "run") is None
        (tmp_path / "run-0.xml").write_bytes(xml(a="passed"))
        (tmp_path / "run-1.xml").write_bytes(xml(b="failure"))
        (tmp_path / "run-full.xml").write_bytes(xml(c="passed"))       # another run
        assert [c.id for c in load_junit_files(tmp_path, "run").cases] == ["t::a", "t::b"]
        (tmp_path / "single.xml").write_bytes(xml(d="passed"))
        assert [c.id for c in load_junit_files(tmp_path, "single").cases] == ["t::d"]
