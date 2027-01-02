# tools.py
from __future__ import annotations
import functools
from langchain_core.tools import tool, BaseTool

from sandbox.docker_sandbox import ExecResult, SandboxError, Sandbox
from sandbox.test_report import OutputLimits, render
from tools.outcome import ToolOutcome


class ToolError(Exception):
    """Call rejected by a tool; the message is the observation."""


def _agent_tool(fn) -> BaseTool:
    """Tool that returns errors as observations, allowing the agent to react to them.
    `fn` returns the observation, or (observation, ToolOutcome). The model sees the text only;
    the ToolOutcome becomes the artifact of the ToolMessage."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            res = fn(*a, **kw)
        except SandboxError as e:
            return f"Sandbox-Error: {e}", ToolOutcome("tool_error")
        except ToolError as e:
            return f"Error: {e}", ToolOutcome("tool_error")
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}", ToolOutcome("tool_error")
        return res if isinstance(res, tuple) else (res, ToolOutcome("ok"))
    return tool(wrapper, response_format="content_and_artifact")


def _test_stats(res: ExecResult) -> dict:
    stats = {"exit": res.exit_code}
    if res.report:          # without a usable report only the exit code is known
        counts = res.report.counts
        stats |= {"passed": counts["passed"], "failed": counts["failed"],
                  "errors": counts["error"], "failed_ids": [c.id for c in res.report.problems]}
    return stats


def build_tools(sb: Sandbox, test_limits: OutputLimits = OutputLimits()) -> list[BaseTool]:

    @_agent_tool
    def read_file(path: str, start: int = 1, end: int | None = None) -> str:
        """Reads a file with line numbers. `path` is relative to the repo root.
        Optional `start`/`end` (1-based, inclusive) select a line range.
        Large files are truncated; the header shows the total line count."""
        return sb.files.read_lines(path, start, end)

    def list_dir(path: str = ".", depth: int = 2) -> str:
        return sb.files.list_dir(path, depth)

    layout = [f"{label}: {', '.join(paths)}" for label, paths in
              (("Source code", sb.repo.source_paths), ("Tests", sb.repo.test_paths)) if paths]
    list_dir.__doc__ = (
            "Lists files below a directory as paths relative to the repo root, `depth` levels "
            f"deep (default 2, max {sb.files.MAX_LIST_DEPTH}). Deeper directories are shown as "
            "'dir/ (N files)'; list them to see their files."
            + ("\n" + "\n".join(layout) if layout else "")
    )
    list_dir = _agent_tool(list_dir)

    @_agent_tool
    def search_files(pattern: str, path: str = ".", glob: str | None = None,
                     case_sensitive: bool = True) -> str:
        """Searches for an extended regex (ERE) in source and test files.
        Returns 'file:line:content' per hit. `path`: file or directory to restrict to.
        `glob`: filename filter such as '*.py'. Use read_file with start/end to see context."""
        return sb.files.search(pattern, path, glob, case_sensitive)

    @_agent_tool
    def edit_file(path: str, old: str, new: str) -> str:
        """Replaces `old` with `new` in the file. `old` must occur exactly once."""
        content = sb.files.read_file(path)          # raw, without line numbers
        n = content.count(old)
        if n != 1:
            raise ToolError(f"'old' appears {n} times; it must appear exactly once.")
        sb.files.write_file(path, content.replace(old, new))
        return "OK"

    @_agent_tool
    def insert_lines(path: str, after_line: int, text: str) -> str:
        """Inserts `text` after line `after_line` without changing existing lines.
        `after_line` is 1-based as shown by read_file; use 0 to insert at the start of the file.
        Include the correct indentation in `text`. Returns the edited region with line numbers."""
        return sb.files.insert_lines(path, after_line, text)

    def run_tests(target: str = ""):
        res = sb.run_tests(target)
        out = render(res.exit_code, res.output, res.report, test_limits)
        return (f"{res.note}\n{out}" if res.note else out, ToolOutcome("ok", tests=_test_stats(res)))

    run_tests.__doc__ = (
            "Runs tests and shows details of failing ones. `target`: optional path to an existing "
            "test file or directory (relative to the repo root). Tests or test groups inside a file "
            "cannot be selected; pass the whole file instead. Omit to run all default tests.\n"
            "Test locations:\n" + sb.runners.describe()
    )
    run_tests_tool = _agent_tool(run_tests)

    @_agent_tool
    def submit(summary: str) -> str:
        """Submits the fix and concludes the episode. `summary`: a brief description of the change."""
        return "Submitted."

    return [read_file, list_dir, search_files, edit_file, insert_lines, run_tests_tool, submit]