"""Trace events interpreted for the graders. The tool names are those of tools.tools, the
interface shared by all agent architectures."""
from __future__ import annotations

import difflib
import json
import posixpath
import re
from functools import cached_property

from repository.repo_config import RepoConfig
from sandbox.paths import is_under

# What a tool does, for the graders. Every tool of tools.tools needs an entry (tested), so a
# new tool is classified on purpose and not silently ignored.
TOOL_KINDS = {"read_file": "read", "list_dir": "list", "search_files": "search",
              "edit_file": "edit", "insert_lines": "edit", "run_tests": "test", "submit": "submit"}
EDIT_TOOLS = frozenset(t for t, kind in TOOL_KINDS.items() if kind == "edit")
# One letter per kind for the trajectory string (graders.grade_trajectory); edits of test files
# get their own letter, because reproducing first is part of the workflow.
KIND_CODES = {"read": "R", "list": "L", "search": "S", "edit": "E", "test": "T", "submit": "X"}
TEST_EDIT_CODE, UNKNOWN_CODE = "U", "?"
_READ_HEADER = re.compile(r"\[.+: (lines (?P<start>\d+)-(?P<end>\d+) of \d+|empty file)\]")
_SEARCH_HIT = re.compile(r"^[^\n:]+:\d+:", re.MULTILINE)
# arguments that equal the default are the same call as without them
_DEFAULTS = {"read_file": {"start": 1, "end": None},
             "list_dir": {"path": ".", "depth": 2},
             "search_files": {"path": ".", "glob": None, "case_sensitive": True},
             "run_tests": {"target": ""}}


class ToolCall:
    def __init__(self, event: dict, repo: RepoConfig, step: int):
        self.repo = repo
        self.step = step                # model calls made so far, i.e. 1 = first
        self.tool: str = event["tool"]
        self.outcome: str = event["outcome"]
        self.args: dict = event.get("args") or {}
        self.tests: dict = event.get("tests") or {}
        self.preview: str = event.get("obs_preview") or ""
        self.ok = self.outcome == "ok"
        self.path = self._normalize(self.args.get("path"))

    def _normalize(self, path) -> str | None:
        """Repo-relative posix path, as PathPolicy.rel but without a file system."""
        if not isinstance(path, str) or not path:
            return None
        path = path.replace("\\", "/")
        root = f"/workspace/{self.repo.id}"
        if path == root or path.startswith(root + "/"):
            path = path[len(root):].lstrip("/")
        return posixpath.normpath(path or ".")

    @property
    def key(self) -> str:
        """Equal for calls with the same effect."""
        defaults = _DEFAULTS.get(self.tool, {})
        args = {**defaults, **self.args}
        if self.path:
            args["path"] = self.path
        if self.tool == "run_tests":
            args["target"] = self._normalize(args["target"]) or ""
        return json.dumps([self.tool, args], sort_keys=True, default=str)

    # ---------- kinds of calls ----------
    @property
    def kind(self) -> str | None:
        """read, list, search, edit, test, submit; None for unknown tools (malformed calls)."""
        return TOOL_KINDS.get(self.tool)

    @property
    def is_test_run(self) -> bool:
        return self.ok and self.tool == "run_tests"

    @property
    def is_edit(self) -> bool:
        return self.ok and self.tool in EDIT_TOOLS and self.path is not None

    @property
    def is_test_edit(self) -> bool:
        return self.is_edit and is_under(self.path, self.repo.test_paths)

    @property
    def is_source_edit(self) -> bool:       # same split as Workspace.get_agent_patches
        sources = self.repo.source_paths
        return (self.is_edit and not self.is_test_edit
                and (not sources or is_under(self.path, sources)))

    @property
    def runs_all_tests(self) -> bool:
        """A successful test run over the default scope: no target, '.', or a target no runner
        can select, which falls back to a full run (DockerSandbox.run_tests; the result then
        starts with a note)."""
        if not self.is_test_run:
            return False
        target = self._normalize(self.args.get("target"))
        first_line = self.preview.split("\n", 1)[0]
        return target in (None, ".") or (first_line.startswith("Note: ") and "ran all tests" in first_line)

    def runs_tests_of(self, files) -> bool:
        """A successful test run that includes any of the test `files`: all tests, or a target
        file or folder containing one of them."""
        if self.runs_all_tests:
            return True
        target = self._normalize(self.args.get("target"))
        return self.is_test_run and target is not None and any(is_under(f, [target]) for f in files)

    @property
    def has_hits(self) -> bool:
        """A successful search whose result lists at least one hit ('file:line:content')."""
        return self.ok and self.tool == "search_files" and bool(_SEARCH_HIT.search(self.preview))

    # ---------- files ----------
    @property
    def file(self) -> str | None:
        """The file the call worked on. A search counts if its hits show that `path` is a file."""
        if not self.ok or self.path is None:
            return None
        if self.tool == "read_file" or self.tool in EDIT_TOOLS:
            return self.path
        if self.tool == "search_files" and self.preview.startswith(self.path + ":"):
            return self.path
        return None

    @property
    def code(self) -> str:
        """Letter of the call in the trajectory string: KIND_CODES, U for a test edit, ? for
        an unknown tool; lower case if the call failed (tool_error or malformed)."""
        letter = (TEST_EDIT_CODE if self.tool in EDIT_TOOLS and self.path is not None
                  and is_under(self.path, self.repo.test_paths)
                  else KIND_CODES.get(self.kind, UNKNOWN_CODE))
        return letter if self.ok else letter.lower()

    def looked_at(self, file: str) -> bool:
        """Read the file or found something in it. Of a long result list only the part in
        `obs_preview` is known."""
        if self.is_edit:
            return False
        return self.file == file or (
            self.ok and self.tool == "search_files"
            and any(line.startswith(file + ":") for line in self.preview.split("\n")))

    @property
    def lines_read(self) -> range | None:
        """Lines a successful read_file showed, from the header of its result (the tool cuts
        long files, so the arguments do not tell). Empty for an empty file, None for other
        calls and results without header."""
        if not (self.ok and self.kind == "read"):
            return None
        m = _READ_HEADER.match(self.preview)
        if not m:
            return None
        return range(int(m["start"]), int(m["end"]) + 1) if m["start"] else range(0)

    @property
    def lines_edited(self) -> int:
        """Added + removed lines of a successful edit."""
        if not self.is_edit:
            return 0
        if self.tool == "insert_lines":
            return len(str(self.args.get("text", "")).splitlines())
        old, new = (str(self.args.get(k, "")).splitlines() for k in ("old", "new"))
        ops = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
        return sum((i2 - i1) + (j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")


class TraceView:
    def __init__(self, events: list[dict], repo: RepoConfig):
        self.events = events
        self.model_calls = [e for e in events if e["kind"] == "model_call"]
        self._repo = repo

    @cached_property
    def calls(self) -> list[ToolCall]:
        out, step = [], 0
        for e in self.events:
            if e["kind"] == "model_call":
                step += 1
            elif e["kind"] == "tool_call":
                out.append(ToolCall(e, self._repo, step))
        return out

    def first(self, kind: str, start: int = 0) -> int | None:
        """Index in `calls` of the first call with the property `kind`."""
        return next((i for i, c in enumerate(self.calls) if i >= start and getattr(c, kind)), None)

    def last(self, kind: str) -> int | None:
        return max((i for i, c in enumerate(self.calls) if getattr(c, kind)), default=None)

    @cached_property
    def steps(self) -> list[list[ToolCall]]:
        """Tool calls per model call, in order; model calls without tool calls are left out."""
        out: dict[int, list[ToolCall]] = {}
        for c in self.calls:
            out.setdefault(c.step, []).append(c)
        return list(out.values())
