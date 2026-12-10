# tools.py
from __future__ import annotations
import functools
from langchain_core.tools import tool, BaseTool

from sandbox.docker_sandbox import SandboxError, Sandbox
from sandbox.test_report import OutputLimits, render


def _safe(fn):
    """Returns errors as observations, allowing the agent to react to them."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except SandboxError as e:
            return f"Sandbox-Error: {e}"
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"
    return wrapper


def build_tools(sb: Sandbox, test_limits: OutputLimits = OutputLimits()) -> list[BaseTool]:

    @tool
    @_safe
    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        """Reads a file with line numbers. `path` is relative to the repo root.
        Optional `start`/`end` (1-based, inclusive) select a line range.
        Large files are truncated; the header shows the total line count."""
        return sb.files.read_lines(path, start, end)

    @tool
    @_safe
    def list_dir(path: str = ".") -> str:
        """Lists the contents of a directory (relative to the repo root)."""
        return sb.files.list_dir(path)

    @tool
    @_safe
    def search_files(pattern: str, path: str = ".", glob: str | None = None,
                     case_sensitive: bool = True) -> str:
        """Searches for an extended regex (ERE) in source and test files.
        Returns 'file:line:content' per hit. `path`: file or directory to restrict to.
        `glob`: filename filter such as '*.py'. Use read_file with start/end to see context."""
        return sb.files.search(pattern, path, glob, case_sensitive)

    @tool
    @_safe
    def edit_file(path: str, old: str, new: str) -> str:
        """Replaces `old` with `new` in the file. `old` must occur exactly once."""
        content = sb.files.read_file(path)          # raw, without line numbers
        n = content.count(old)
        if n != 1:
            return f"Error: 'old' appears {n} times; it must appear exactly once."
        sb.files.write_file(path, content.replace(old, new))
        return "OK"

    @tool
    @_safe
    def insert_lines(path: str, after_line: int, text: str) -> str:
        """Inserts `text` after line `after_line` without changing existing lines.
        `after_line` is 1-based as shown by read_file; use 0 to insert at the start of the file.
        Include the correct indentation in `text`. Returns the edited region with line numbers."""
        return sb.files.insert_lines(path, after_line, text)

    def run_tests(target: str = "", test: str | None = None, runner: str | None = None) -> str:
        res = sb.run_tests(target=target, test=test, runner_name=runner)
        return render(res.exit_code, res.output, res.report, test_limits)

    run_tests.__doc__ = (
            "Runs tests. `target`: optional file or directory path (relative to the repo root) "
            "inside a runner's scope; omit to run the runner's full scope. "
            "`test`: optional name of a single test inside the `target` file, where the runner "
            "supports it (e.g. 'test_foo') "
            "`runner`: optional runner name; chosen from the target path if omitted.\n"
            "Available runners:\n" + sb.runners.describe()
    )
    run_tests_tool = tool(_safe(run_tests))

    @tool
    def submit(summary: str) -> str:
        """Submits the fix and concludes the episode. `summary`: a brief description of the change."""
        return "Submitted."

    return [read_file, list_dir, search_files, edit_file, insert_lines, run_tests_tool, submit]