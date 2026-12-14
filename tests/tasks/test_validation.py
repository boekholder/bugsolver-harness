"""Task validation, pure part: plausibility checks. Stored baseline: tests/runner/test_validation.py"""
from __future__ import annotations

import pytest

from sandbox.docker_sandbox import ExecResult
from sandbox.test_report import parse_junit
from tasks.validation import check


def run(**cases: str) -> ExecResult:
    """cases: JUnit id (classname__name, '__' -> '::') -> passed | failure | error | skipped"""
    body = ""
    for key, status in cases.items():
        cls, name = key.split("__")
        inner = "" if status == "passed" else f"<{status}/>"
        body += f"<testcase classname='{cls}' name='{name}'>{inner}</testcase>"
    xml = f"<testsuite>{body}</testsuite>".encode()
    return ExecResult(0 if all(s == "passed" for s in cases.values()) else 1, "raw",
                      parse_junit([xml]), [xml])


def runs(bug=None, gold=None, f2p=None, p2p=None) -> dict:
    out = {"base-bug": bug or run(t__f="failure", t__p="passed", t__o="passed"),
           "base-gold": gold or run(t__f="passed", t__p="passed", t__o="passed"),
           "select-f2p": f2p or run(t__f="passed")}
    if p2p is not False:
        out["select-p2p"] = p2p or run(t__p="passed")
    return out


class TestCheck:
    def test_valid(self):
        v = check(runs(), n_f2p=1, n_p2p=1)
        assert v.ok, v.errors
        assert (v.f2p_ids, v.p2p_ids, v.warnings) == (["t::f"], ["t::p"], [])
        assert v.counts["base-bug"] == {"failed": 1, "passed": 2}

    def test_without_p2p(self):
        v = check(runs(p2p=False), n_f2p=1, n_p2p=0)
        assert v.ok and v.p2p_ids == []

    def test_error_counts_as_red_before_gold(self):
        assert check(runs(bug=run(t__f="error", t__p="passed")), 1, 1).ok

    @pytest.mark.parametrize("bug, gold, message", [
        (run(t__f="passed", t__p="passed"), None, "F2P expected error/failed in base-bug"),
        (run(t__p="passed"), None, "t::f (missing)"),
        (None, run(t__f="failure", t__p="passed"), "F2P expected passed in base-gold"),
        (run(t__f="failure", t__p="failure"), None, "P2P expected passed in base-bug"),
        (None, run(t__f="passed", t__p="skipped"), "P2P expected passed in base-gold"),
    ])
    def test_implausible(self, bug, gold, message):
        v = check(runs(bug=bug, gold=gold), 1, 1)
        assert not v.ok and any(message in e for e in v.errors), v.errors

    def test_entry_selects_nothing(self):
        v = check(runs(f2p=run(t__f="passed")), n_f2p=2, n_p2p=1)
        assert any("2 entries in task.yaml, but only 1" in e for e in v.errors)

    def test_overlap(self):
        v = check(runs(p2p=run(t__p="passed", t__f="passed")), 1, 1)
        assert any("both F2P and P2P: t::f" in e for e in v.errors)

    def test_selected_test_not_in_suite(self):
        v = check(runs(f2p=run(t__x="passed")), 1, 1)
        assert any("missing from the base-gold suite run: t::x" in e for e in v.errors)

    def test_no_f2p(self):
        v = check(runs(), n_f2p=0, n_p2p=1)
        assert "task lists no fail_to_pass_tests" in v.errors

    @pytest.mark.parametrize("result, message", [
        (ExecResult(0, "ok"), "no report config"),
        (ExecResult(4, "usage error", parse_junit([])), "no test ran (exit code 4)"),
    ])
    def test_no_report(self, result, message):
        v = check(runs(f2p=result), 1, 1)
        assert not v.ok and message in v.errors[0]
        assert v.f2p_ids == []

    def test_warnings(self):
        bug = run(t__f="failure", t__p="passed", t__u="failure", t__b="failure")
        gold = run(t__f="passed", t__p="passed", t__u="passed", t__b="failure")
        v = check(runs(bug=bug, gold=gold), 1, 1)
        assert v.ok                                         # hints, no errors
        assert v.warnings == ["1 tests fail in base-gold and count for no regression: t::b",
                              "1 tests are fixed by the gold patch but not listed as F2P: t::u"]
