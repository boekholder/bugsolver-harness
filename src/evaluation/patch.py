"""Git diffs as data: which files and lines a patch changes."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

Status = Literal["A", "D", "M", "R"]

_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_ESCAPE = re.compile(r"\\([0-7]{3}|.)")
_ESCAPED = {"n": b"\n", "t": b"\t", "r": b"\r", "a": b"\a", "b": b"\b", "f": b"\f", "v": b"\v"}


@dataclass
class FileDiff:
    old_path: str
    new_path: str               # differs from old_path for renames only
    status: Status = "M"
    added: int = 0
    removed: int = 0
    # Lines of the old side the change touches: removed or replaced lines, and for a pure
    # insertion both of its neighbours.
    old_lines: set[int] = field(default_factory=set)

    @property
    def changed(self) -> int:
        return self.added + self.removed

    @property
    def paths(self) -> set[str]:
        return {self.old_path, self.new_path}


def _unquote(path: str) -> str:
    """Git quotes paths with special characters: "a/\\303\\244.txt"."""
    path = path.rstrip("\t\r")
    if not (len(path) >= 2 and path[0] == path[-1] == '"'):
        return path
    out, pos, body = b"", 0, path[1:-1]
    for m in _ESCAPE.finditer(body):
        c = m[1]
        out += body[pos:m.start()].encode()
        out += bytes([int(c, 8)]) if len(c) == 3 else _ESCAPED.get(c, c.encode())
        pos = m.end()
    return (out + body[pos:].encode()).decode(errors="replace")


def _header_path(rest: str) -> str:
    """Path from 'a/x b/x'. Both sides are equal here, renames have their own header lines."""
    half = rest[:len(rest) // 2] if len(rest) % 2 else rest
    return _unquote(half)[2:]


def parse_patch(text: str) -> list[FileDiff]:
    files: list[FileDiff] = []
    f: FileDiff | None = None
    old = new = 0               # lines left in the current hunk
    line_no = 0                 # next line of the old side
    replacing = False           # added lines follow removed ones
    for line in text.split("\n"):       # not splitlines(): content may contain other separators
        if old > 0 or new > 0:          # inside a hunk, e.g. a removed '-- x' looks like a header
            if line.startswith("+"):
                new -= 1
                f.added += 1
                if not replacing:
                    f.old_lines |= {line_no - 1, line_no}
            elif line.startswith("-"):
                old -= 1
                f.removed += 1
                f.old_lines.add(line_no)
                line_no += 1
                replacing = True
            elif not line.startswith("\\"):     # '\ No newline at end of file'
                old, new, line_no = old - 1, new - 1, line_no + 1
                replacing = False
        elif line.startswith("diff --git "):
            path = _header_path(line[len("diff --git "):].rstrip("\r"))
            files.append(f := FileDiff(path, path))
        elif f is None:
            continue
        elif m := _HUNK.match(line):
            old, new = (int(n) if n is not None else 1 for n in (m[2], m[3]))
            replacing = False
            line_no = int(m[1]) + (old == 0)    # '-k,0': inserted after line k
        elif line.startswith("new file mode"):
            f.status = "A"
        elif line.startswith("deleted file mode"):
            f.status = "D"
        elif line.startswith("rename from "):
            f.status, f.old_path = "R", _unquote(line[len("rename from "):])
        elif line.startswith("rename to "):
            f.new_path = _unquote(line[len("rename to "):])
    return files
