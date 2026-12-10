"""JUnit XML parsing and rendering (sandbox/test_report.py): pure logic, no Docker.

Fixtures mimic the dialects of common runners: pytest (root <testsuites>, xunit1 `file`),
Maven Surefire (root <testsuite>, reruns), and nested suites as written by Jest/Go tools."""
from __future__ import annotations

import sandbox.test_report as tr

PYTEST = b"""<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" errors="0" failures="1" skipped="1" tests="4">
  <testcase classname="tests.test_arithmetic" name="test_ok" file="tests/test_arithmetic.py" time="0.01"/>
  <testcase classname="tests.test_arithmetic" name="test_prime[3]" file="tests/test_arithmetic.py" time="0.02">
    <failure message="assert False is True">def test_prime(n):
&gt;       assert is_prime(n) is True
E       assert False is True</failure>
  </testcase>
  <testcase classname="tests.test_arithmetic" name="test_skip"><skipped message="not today"/></testcase>
  <testcase classname="" name="tests.test_broken"><error message="collection failure">ImportError: x</error></testcase>
</testsuite></testsuites>"""

SUREFIRE = b"""<testsuite name="com.acme.MathTest" tests="2">
  <testcase classname="com.acme.MathTest" name="flaky"><flakyFailure message="first try"/></testcase>
  <testcase classname="com.acme.MathTest" name="broken">
    <failure message="expected 3">trace</failure><rerunFailure message="again"/>
  </testcase>
</testsuite>"""

NESTED = b"""<testsuites><testsuite name="outer"><testsuite name="inner">
  <testcase classname="pkg" name="TestA"/></testsuite></testsuite></testsuites>"""


def statuses(report):
    return {c.id: c.status for c in report.cases}


class TestParse:
    def test_pytest(self):
        r = tr.parse_junit([PYTEST])
        assert statuses(r) == {
            "tests.test_arithmetic::test_ok": "passed",
            "tests.test_arithmetic::test_prime[3]": "failed",
            "tests.test_arithmetic::test_skip": "skipped",
            "tests.test_broken": "error",            # empty classname: name only
        }
        failed = r.cases[1]
        assert failed.message == "assert False is True"
        assert failed.details.endswith("E       assert False is True")
        assert failed.file == "tests/test_arithmetic.py" and failed.time == 0.02

    def test_surefire_reruns_use_final_outcome(self):
        assert statuses(tr.parse_junit([SUREFIRE])) == {
            "com.acme.MathTest::flaky": "passed", "com.acme.MathTest::broken": "failed"}

    def test_nested_suites(self):
        assert statuses(tr.parse_junit([NESTED])) == {"pkg::TestA": "passed"}

    def test_multiple_documents_are_merged(self):
        assert len(tr.parse_junit([PYTEST, SUREFIRE, NESTED]).cases) == 7

    def test_message_falls_back_to_first_text_line(self):
        xml = b"<testsuite><testcase name='t'><failure>line1\nline2</failure></testcase></testsuite>"
        assert tr.parse_junit([xml]).cases[0].message == "line1"

    def test_invalid_and_oversized_documents_are_skipped(self, monkeypatch):
        monkeypatch.setattr(tr, "MAX_REPORT_BYTES", len(NESTED))
        assert statuses(tr.parse_junit([b"<testsuite><testcase", PYTEST, NESTED])) == {
            "pkg::TestA": "passed"}

    def test_counts(self):
        c = tr.parse_junit([PYTEST]).counts
        assert (c["passed"], c["failed"], c["error"], c["skipped"]) == (1, 1, 1, 1)


class TestRender:
    def test_summary_and_failures(self):
        out = tr.render(1, "raw", tr.parse_junit([PYTEST]))
        lines = out.splitlines()
        assert lines[0] == "exit_code=1 | 1 passed, 1 failed, 1 errors, 1 skipped"
        assert "FAILED tests.test_arithmetic::test_prime[3]" in lines
        assert "ERROR tests.test_broken" in lines
        assert "  | E       assert False is True" in lines
        assert "raw" not in out and "test_ok" not in out and "test_skip" not in out

    def test_all_passed_is_one_line(self):
        assert tr.render(0, "raw", tr.parse_junit([NESTED])) == \
            "exit_code=0 | 1 passed, 0 failed, 0 errors, 0 skipped"

    def test_limits(self):
        cases = "".join(f"<testcase name='t{i}'><failure>{'x\n' * 50}last</failure></testcase>"
                        for i in range(8))
        report = tr.parse_junit([f"<testsuite>{cases}</testsuite>"])
        out = tr.render(1, "", report, tr.OutputLimits(max_problems=2, max_detail_lines=3))
        assert out.count("FAILED ") == 2
        assert "(+6 more failing tests not shown)" in out
        assert out.splitlines()[2:6] == ["  x", "  | x", "  | x", "  | last"]

    def test_long_lines_are_shortened(self):
        report = tr.parse_junit([f"<testsuite><testcase name='t'><failure message='{'m' * 500}'/></testcase></testsuite>"])
        line = tr.render(1, "", report, tr.OutputLimits(max_line_chars=10)).splitlines()[2]
        assert line == "  " + "m" * 10 + "..."

    def test_no_report_config_shows_head_and_tail(self):
        raw = "HEAD" + "x" * 5000 + "TAIL"
        out = tr.render(2, raw, None, tr.OutputLimits(raw_head_chars=10, raw_tail_chars=10))
        assert out.startswith("exit_code=2\nHEAD") and out.endswith("TAIL")
        assert "[... 4988 chars omitted ...]" in out

    def test_missing_report_is_flagged(self):
        out = tr.render(1, "SyntaxError: invalid syntax", tr.TestReport())
        assert out == "exit_code=1 (no test report produced)\nSyntaxError: invalid syntax"

    def test_nonzero_exit_without_failing_case_adds_raw_output(self):
        out = tr.render(124, "boom\n[Timeout after 30s]", tr.parse_junit([NESTED]))
        assert out.startswith("exit_code=124 | 1 passed")
        assert "non-zero exit code" in out and out.endswith("[Timeout after 30s]")
