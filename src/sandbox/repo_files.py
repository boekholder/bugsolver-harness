from __future__ import annotations

from pathlib import Path

from sandbox.errors import SandboxError
from sandbox.git_util import GitError, grep, visible_files
from sandbox.paths import PathPolicy


class RepoFiles:
    """Host-side file operations for the agent (read, list, search, write)."""

    def __init__(self, policy: PathPolicy, repo, git_dir: Path | None = None):
        self.policy = policy
        self.repo = repo
        self.root = policy.host_dir
        self.git_dir = git_dir

    # ---------- read / write ----------
    def read_file(self, path: str) -> str:
        """Raw content, unchanged (used by edit_file)."""
        p = self.policy.read(path)
        if not p.is_file():
            raise SandboxError(f"Not a file: {path}")
        with open(p, encoding="utf-8", newline="") as f:
            return f.read()

    def read_lines(self, path: str, start: int = 1, end: int | None = None,
                   max_chars: int = 10_000) -> str:
        """Numbered view for the agent. 1-based, `end` inclusive."""
        lines = self.read_file(path).splitlines()
        total = len(lines)
        if total == 0:
            return f"[{path}: empty file]"
        if start < 1 or start > total:
            raise SandboxError(f"start={start} out of range (file has {total} lines)")
        end = total if end is None else min(end, total)
        if end < start:
            raise SandboxError(f"end={end} is smaller than start={start}")

        out: list[str] = []
        size, last = 0, start - 1
        for i in range(start, end + 1):
            row = f"{i:>5}| {lines[i - 1]}"
            if size + len(row) + 1 > max_chars and out:
                break
            out.append(row)
            size += len(row) + 1
            last = i

        footer = ""
        if last < end:
            footer = f"\n... (truncated at line {last}; continue with start={last + 1})"
        elif last < total:
            footer = f"\n... ({total - last} more lines; use start={last + 1})"
        return f"[{path}: lines {start}-{last} of {total}]\n" + "\n".join(out) + footer

    def write_file(self, path: str, content: str) -> None:
        p = self.policy.write(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(content)

    def insert_lines(self, path: str, after_line: int, text: str, context: int = 2) -> str:
        """Inserts `text` after line `after_line` (1-based; 0 = start of file).
        Keeps the file's newline style. Returns a numbered view around the inserted block."""
        if not text:
            raise SandboxError("text must not be empty")
        content = self.read_file(path)
        lines = content.splitlines(keepends=True)
        total = len(lines)
        if after_line < 0 or after_line > total:
            raise SandboxError(f"after_line={after_line} out of range (0-{total}; file has {total} lines)")

        nl = "\r\n" if "\r\n" in content else "\n"
        new_lines = [ln + nl for ln in text.splitlines()]
        if after_line == total and total and not lines[-1].endswith(("\n", "\r")):
            lines[-1] += nl                                 # last line had no trailing newline
        lines[after_line:after_line] = new_lines
        self.write_file(path, "".join(lines))

        first = after_line + 1
        last = after_line + len(new_lines)
        return self.read_lines(path, max(1, first - context), last + context)

    # ---------- list ----------
    MAX_LIST_DEPTH = 4

    def list_dir(self, path: str = ".", depth: int = 2, limit: int = 150) -> str:
        """Repo-relative paths of the files below `path`, up to `depth` levels deep.
        Directories at the depth limit are collapsed to 'dir/ (N files)'. If there are more
        than `limit` entries, the depth is reduced; at depth 1 the list is cut off."""
        p = self.policy.read(path)
        if not p.is_dir():
            raise SandboxError(f"Not a directory: {path}")
        rel = self.policy.rel(path)
        prefix = "" if rel == "." else rel + "/"
        specs = [] if rel == "." else [f":(top,literal){rel}"]
        files = [f for f in visible_files(self.root, *specs, git_dir=self.git_dir)
                 if self.policy.listable(f)]
        if not files:
            return "(empty)"

        requested = max(1, min(depth, self.MAX_LIST_DEPTH))
        d = requested
        while True:
            entries = self._collapse(files, prefix, d)
            if len(entries) <= limit or d == 1:
                break
            d -= 1

        lines = [e if n is None else f"{e}/ ({n} file{'s' if n != 1 else ''})"
                 for e, n in entries[:limit]]
        if d < requested:
            lines.append(f"... (depth reduced to {d} because of size; list a subdirectory for more)")
        if len(entries) > limit:
            lines.append(f"... ({len(entries) - limit} more entries; list a subdirectory)")
        return "\n".join(lines)

    def _collapse(self, files: list[str], prefix: str, depth: int) -> list[tuple[str, int | None]]:
        """(path, None) for files within `depth`, (dir, file count) for deeper directories."""
        dirs: dict[str, int] = {}
        out: list[tuple[str, int | None]] = []
        for f in files:
            parts = f[len(prefix):].split("/")
            if len(parts) <= depth:
                out.append((f, None))
            else:                                           # files are listable, so their dirs are too
                d = prefix + "/".join(parts[:depth])
                dirs[d] = dirs.get(d, 0) + 1
        out += dirs.items()
        return sorted(out, key=lambda e: e[0].split("/"))

    # ---------- search ----------
    def search(self, pattern: str, path: str = ".", glob: str | None = None,
               case_sensitive: bool = True, limit: int = 50) -> str:
        if not pattern:
            raise SandboxError("pattern must not be empty")
        limit = max(1, min(limit, 200))

        roots = [path] if path != "." else [*self.repo.source_paths, *self.repo.test_paths]
        specs: list[str] = []
        for root in roots:
            base = self.policy.read(root)                   # permission check
            if not base.exists():
                continue
            rel = self.policy.rel(root)
            if base.is_dir() and glob:
                specs.append(f":(glob){'' if rel == '.' else rel + '/'}**/{glob}")
            else:
                specs.append(":(top)" if rel == "." else f":(top,literal){rel}")   # ':(top).' matches nothing
        if not specs:
            return "No results."

        try:
            hits = grep(pattern, specs, self.root, ignore_case=not case_sensitive,
                        git_dir=self.git_dir)
        except GitError as e:
            raise SandboxError(f"Search failed: {e}")
        if not hits:
            return "No results."

        result = "\n".join(h[:200] for h in hits[:limit])
        if len(hits) > limit:
            result += f"\n... ({len(hits) - limit} more; narrow the search with `path` or `glob`)"
        return result