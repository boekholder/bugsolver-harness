"""Agent tools (tools/tools.py) against a real Sandbox/RepoFiles without Docker (see conftest).

Tools never raise: errors come back as observation strings, so tests check the returned text
and that the file system is unchanged after a rejected call."""
from __future__ import annotations

from dataclasses import replace

import pytest

from sandbox.docker_sandbox import ExecResult
from tools.tools import build_tools


@pytest.fixture
def tools(sandbox) -> dict:
    return {t.name: t for t in build_tools(sandbox)}


@pytest.fixture
def host(sandbox):
    return sandbox.host_dir


def call(tools, name, **args) -> str:
    return tools[name].invoke(args)


def read_bytes(host, rel) -> str:
    return (host / rel).read_bytes().decode()


def test_tool_set(tools):
    assert set(tools) == {"read_file", "list_dir", "search_files", "edit_file",
                          "insert_lines", "run_tests", "submit"}


def test_every_tool_has_a_kind_for_the_graders(tools):
    """A new tool needs an entry in evaluation.trace_view.TOOL_KINDS."""
    from evaluation.trace_view import TOOL_KINDS
    assert set(tools) == set(TOOL_KINDS)


# ---------- read_file ----------
class TestReadFile:
    def test_numbered_full_file(self, tools):
        out = call(tools, "read_file", path="src/app.py")
        assert out.startswith("[src/app.py: lines 1-6 of 6]")
        assert "    1| def add(a, b):" in out
        assert "    6|     return a - b" in out

    def test_range(self, tools):
        out = call(tools, "read_file", path="src/app.py", start=5, end=6)
        assert out.splitlines() == ["[src/app.py: lines 5-6 of 6]",
                                    "    5| def sub(a, b):",
                                    "    6|     return a - b"]

    def test_partial_range_hints_continuation(self, tools):
        out = call(tools, "read_file", path="src/app.py", start=1, end=2)
        assert out.endswith("... (4 more lines; use start=3)")

    def test_end_is_clamped(self, tools):
        assert "lines 5-6 of 6" in call(tools, "read_file", path="src/app.py", start=5, end=99)

    def test_start_out_of_range(self, tools):
        out = call(tools, "read_file", path="src/app.py", start=7)
        assert out.startswith("Sandbox-Error:") and "out of range" in out

    def test_readonly_path_is_readable(self, tools):
        assert "readonly docs" in call(tools, "read_file", path="docs/readme.md")

    def test_container_absolute_path(self, tools):
        assert "def add" in call(tools, "read_file", path="/workspace/demo/src/app.py")

    @pytest.mark.parametrize("path", ["secret/key.txt", "../outside.txt"])
    def test_forbidden_paths(self, tools, path):
        assert call(tools, "read_file", path=path).startswith("Sandbox-Error:")

    def test_directory_is_not_a_file(self, tools):
        assert "Not a file" in call(tools, "read_file", path="src")

    def test_end_smaller_start(self, tools):
        assert "smaller than start" in call(tools, "read_file", path="src/app.py", start=3, end=2)


# ---------- list_dir ----------
class TestListDir:
    def test_root_default_depth_two(self, tools):
        out = call(tools, "list_dir").splitlines()
        # no secret/, no ignored build/, no root files outside the permitted paths
        assert out == ["docs/readme.md", "src/app.py", "src/util/ (1 file)", "tests/test_app.py"]

    def test_depth_one_collapses_dirs(self, tools):
        assert call(tools, "list_dir", depth=1).splitlines() == [
            "docs/ (1 file)", "src/ (2 files)", "tests/ (1 file)"]

    def test_subdir_paths_are_repo_relative(self, tools):
        assert call(tools, "list_dir", path="src").splitlines() == [
            "src/app.py", "src/util/helpers.txt"]

    def test_depth_is_clamped(self, tools, host):
        (host / "src/a/b/c/d/e").mkdir(parents=True)
        (host / "src/a/b/c/d/e/deep.txt").write_text("x\n")
        out = call(tools, "list_dir", path="src", depth=99)
        assert "src/a/b/c/d/ (1 file)" in out.splitlines()
        assert call(tools, "list_dir", path="src", depth=0) == call(tools, "list_dir", path="src", depth=1)

    def test_too_many_entries_reduce_depth(self, sandbox, host):
        for i in range(5):
            (host / f"src/pkg{i}").mkdir()
            (host / f"src/pkg{i}/f.txt").write_text("x\n")
            (host / f"src/pkg{i}/g.txt").write_text("x\n")
        # depth 2: 12 entries, depth 1: 7 (app.py, pkg0-4/, util/)
        out = sandbox.files.list_dir("src", depth=2, limit=7).splitlines()
        assert out[0] == "src/app.py" and "src/pkg0/ (2 files)" in out and len(out) == 8
        assert out[-1].startswith("... (depth reduced to 1")

    def test_truncated_at_depth_one(self, sandbox, host):
        for i in range(5):
            (host / f"src/f{i}.txt").write_text("x\n")
        out = sandbox.files.list_dir("src", depth=1, limit=3).splitlines()
        assert len(out) == 4 and out[-1] == "... (4 more entries; list a subdirectory)"

    def test_untracked_new_file_is_listed(self, tools, host):
        (host / "src" / "new.py").write_text("x = 1\n")
        assert "src/new.py" in call(tools, "list_dir", path="src").splitlines()

    def test_not_a_directory(self, tools):
        assert "Not a directory" in call(tools, "list_dir", path="src/app.py")

    def test_description_names_source_and_test_paths(self, tools):
        desc = tools["list_dir"].description
        assert "Source code: src" in desc and "Tests: tests" in desc
        assert list(tools["list_dir"].args) == ["path", "depth"]


# ---------- search_files ----------
class TestSearchFiles:
    def test_hit_format(self, tools):
        assert call(tools, "search_files", pattern="def sub") == "src/app.py:5:def sub(a, b):"

    def test_default_scope_is_source_and_tests(self, tools):
        out = call(tools, "search_files", pattern="def ")
        assert "src/app.py:1:" in out and "tests/test_app.py:1:" in out
        assert call(tools, "search_files", pattern="readonly docs") == "No results."

    def test_glob(self, tools):
        out = call(tools, "search_files", pattern="a", path="src", glob="*.txt")
        assert out and all(l.startswith("src/util/helpers.txt:") for l in out.splitlines())

    def test_case_insensitive(self, tools):
        assert call(tools, "search_files", pattern="beta") == "No results."
        assert "helpers.txt:2:Beta" in call(tools, "search_files", pattern="beta",
                                            case_sensitive=False)

    def test_extended_regex(self, tools):
        assert "app.py:1:" in call(tools, "search_files", pattern="def (add|mul)\\(")

    def test_empty_pattern(self, tools):
        assert "must not be empty" in call(tools, "search_files", pattern="")

    def test_forbidden_path(self, tools):
        assert call(tools, "search_files", pattern="x", path="secret").startswith("Sandbox-Error:")


# ---------- edit_file ----------
class TestEditFile:
    def test_replaces_unique_match(self, tools, host):
        assert call(tools, "edit_file", path="src/app.py",
                    old="return a - b", new="return b - a") == "OK"
        assert "return b - a" in read_bytes(host, "src/app.py")

    @pytest.mark.parametrize("old, n", [("nope", 0), ("(a, b)", 2)])
    def test_requires_exactly_one_match(self, tools, host, old, n):
        before = read_bytes(host, "src/app.py")
        out = call(tools, "edit_file", path="src/app.py", old=old, new="x")
        assert out.startswith("Error:") and f"appears {n} times" in out
        assert read_bytes(host, "src/app.py") == before

    def test_readonly_is_not_writable(self, tools, host):
        out = call(tools, "edit_file", path="docs/readme.md", old="readonly", new="x")
        assert "Writing not permitted" in out
        assert read_bytes(host, "docs/readme.md") == "readonly docs\n"

    def test_preserves_crlf(self, tools, host):
        (host / "src" / "win.txt").write_bytes(b"a\r\nb\r\n")
        call(tools, "edit_file", path="src/win.txt", old="b", new="c")
        assert read_bytes(host, "src/win.txt") == "a\r\nc\r\n"


# ---------- insert_lines ----------
class TestInsertLines:
    @pytest.fixture
    def put(self, host):
        def _put(content: str, rel="src/f.txt"):
            (host / rel).write_bytes(content.encode())
            return rel
        return _put

    @pytest.mark.parametrize("initial, after, text, expected", [
        ("a\nb\n", 1, "x", "a\nx\nb\n"),                     # middle
        ("a\nb\n", 0, "x\ny", "x\ny\na\nb\n"),               # start, multiple lines
        ("a\nb\n", 2, "x", "a\nb\nx\n"),                     # end
        ("a\nb", 2, "x", "a\nb\nx\n"),                       # end, no trailing newline
        ("a\r\nb\r\n", 1, "x\ny", "a\r\nx\r\ny\r\nb\r\n"),   # CRLF kept
        ("a\nb\n", 1, "x\r\ny", "a\nx\ny\nb\n"),             # text newlines normalized
        ("", 0, "x", "x\n"),                                 # empty file
        ("a\nb\n", 1, "x\n", "a\nx\nb\n"),                   # trailing newline in text
        ("a\nb\n", 1, "    indented", "a\n    indented\nb\n"),
    ])
    def test_content(self, tools, host, put, initial, after, text, expected):
        rel = put(initial)
        out = call(tools, "insert_lines", path=rel, after_line=after, text=text)
        assert not out.startswith(("Error", "Sandbox-Error")), out
        assert read_bytes(host, rel) == expected

    def test_existing_lines_untouched(self, tools, host):
        before = read_bytes(host, "src/app.py").splitlines()
        call(tools, "insert_lines", path="src/app.py", after_line=2, text="    # note")
        after = read_bytes(host, "src/app.py").splitlines()
        assert after[:2] + after[3:] == before and after[2] == "    # note"

    def test_returns_numbered_context(self, tools, put):
        rel = put("a\nb\nc\nd\ne\n")
        out = call(tools, "insert_lines", path=rel, after_line=2, text="X")
        assert out.splitlines() == ["[src/f.txt: lines 1-5 of 6]", "    1| a", "    2| b",
                                    "    3| X", "    4| c", "    5| d",
                                    "... (1 more lines; use start=6)"]

    @pytest.mark.parametrize("after", [-1, 3])
    def test_out_of_range(self, tools, host, put, after):
        rel = put("a\nb\n")
        out = call(tools, "insert_lines", path=rel, after_line=after, text="x")
        assert "out of range" in out and read_bytes(host, rel) == "a\nb\n"

    def test_empty_text(self, tools, host, put):
        rel = put("a\n")
        assert "must not be empty" in call(tools, "insert_lines", path=rel, after_line=1, text="")
        assert read_bytes(host, rel) == "a\n"

    def test_readonly_is_not_writable(self, tools, host):
        out = call(tools, "insert_lines", path="docs/readme.md", after_line=0, text="x")
        assert "Writing not permitted" in out
        assert read_bytes(host, "docs/readme.md") == "readonly docs\n"

    def test_missing_file(self, tools):
        assert "Not a file" in call(tools, "insert_lines", path="src/nope.py",
                                    after_line=0, text="x")


# ---------- run_tests (exec faked, argv building real) ----------
class TestRunTests:
    def test_description_lists_runners(self, tools):
        desc = tools["run_tests"].description
        assert "- tests (default): unit tests\n" in desc
        assert "- .: whole suite [always runs completely]" in desc
        assert "test groups inside a file cannot be selected" in desc

    def test_target_is_the_only_parameter(self, tools):
        assert list(tools["run_tests"].args) == ["target"]

    def test_default_runner_full_scope(self, tools, sandbox):
        assert call(tools, "run_tests") == "exit_code=0\n1 passed"
        assert sandbox.exec.calls == [(["run-tests", "-q"], "demo", 30)]

    def test_target(self, tools, sandbox):
        call(tools, "run_tests", target="tests/test_app.py")
        assert sandbox.exec.calls[-1][0] == ["run-tests", "-q", "tests/test_app.py"]

    @pytest.mark.parametrize("target", [".", "/workspace/demo"])
    def test_repo_root_runs_everything(self, tools, sandbox, target):
        assert call(tools, "run_tests", target=target) == "exit_code=0\n1 passed"
        assert sandbox.exec.calls[-1][0] == ["run-tests", "-q"]

    def test_runner_without_target_support_runs_full_scope(self, tools, sandbox):
        out = call(tools, "run_tests", target="src/app.py")         # covered by '.' only
        assert sandbox.exec.calls[-1][0] == ["run-all"]
        assert out == ("Note: 'src/app.py' cannot be run separately; ran all tests in '.' instead.\n"
                       "exit_code=0\n1 passed")

    def test_path_without_tests_runs_default(self, junit_sandbox):
        sb = junit_sandbox(args=[])                                 # only runner covers 'tests'
        sb.read_container_files = lambda _: {}
        out = {t.name: t for t in build_tools(sb)}["run_tests"].invoke({"target": "src/app.py"})
        assert sb.exec.calls[0][0] == ["run-tests"]
        assert out.startswith("Note: 'src/app.py' is not a test location; ran all tests in 'tests'")

    def test_scope_selects_runner(self, sandbox):
        runner = sandbox.repo.default_runner
        e2e = replace(runner, name="e2e", command=["run-e2e"], target_args=["--only={target}"],
                      scope="src")
        sandbox.runners.repo = replace(sandbox.repo, test_runners=(runner, e2e))
        sandbox.run_tests("src/app.py")
        assert sandbox.exec.calls[-1][0] == ["run-e2e", "--only=src/app.py"]

    def test_output_without_report_keeps_head_and_tail(self, tools, sandbox):
        sandbox.exec.result = ExecResult(1, "HEAD" + "x" * 5000 + "TAIL")
        out = call(tools, "run_tests")
        assert out.startswith("exit_code=1\nHEAD") and out.endswith("TAIL")
        assert "chars omitted" in out and len(out) < 4200

    @pytest.mark.parametrize("args, msg", [
        ({"target": "-rf"}, "must not start with '-'"),
        ({"target": "tests/missing.py"}, "Not found"),
        ({"target": "secret/key.txt"}, "Reading not permitted"),
        ({"target": "tests/test_app.py::test_add"}, "pass the file that contains them"),
        ({"target": "tests/test_app.py::TestApp"}, "pass the file that contains them"),
    ])
    def test_rejected_without_exec(self, tools, sandbox, args, msg):
        out = call(tools, "run_tests", **args)
        assert out.startswith("Sandbox-Error:") and msg in out
        assert sandbox.exec.calls == []


def test_submit(tools):
    assert call(tools, "submit", summary="fixed it") == "Submitted."
