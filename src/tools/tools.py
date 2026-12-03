# tools.py
from __future__ import annotations
import functools
from langchain_core.tools import tool, BaseTool

from sandbox.docker_sandbox import SandboxError, Sandbox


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

def build_tools(sb: Sandbox) -> list[BaseTool]:

    @tool
    @_safe
    def read_file(path: str) -> str:
        """Reads a file. `path` is relative to the repo root, e.g., 'src/utils.py'."""
        return sb.read_file(path)

    @tool
    @_safe
    def list_dir(path: str = ".") -> str:
        """Lists the contents of a directory (relative to the repo root)"""
        return sb.list_dir(path)

    @tool
    @_safe
    def grep(pattern: str, path: str = ".") -> str:
        """Searches for a regex in source and test files. Returns 'file:line: content'."""
        return sb.grep(pattern, path)

    @tool
    @_safe
    def edit_file(path: str, old: str, new: str) -> str:
        """Replaces `old` with `new` in the file. `old` must occur exactly once."""
        content = sb.read_file(path)
        n = content.count(old)
        if n != 1:
            return f"Error: 'old' appears {n} times; it must appear exactly once."
        sb.write_file(path, content.replace(old, new))
        return "OK"

    @tool
    @_safe
    def run_tests(target: str = "") -> str:
        """Runs tests. Optional `target` (file or directory, e.g., 'tests/test_x.py')."""
        res = sb.run_tests(target=target)
        return f"exit_code={res.exit_code}\n{res.output[-4000:]}"

    @tool
    def submit(summary: str) -> str:
        """Submits the fix and concludes the episode. `summary`: a brief description of the change."""
        return "Submitted."

    return [read_file, list_dir, grep, edit_file, run_tests, submit]