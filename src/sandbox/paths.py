from __future__ import annotations

from pathlib import Path
from typing import Iterable

from sandbox.errors import SandboxError


def is_under(rel: str, roots: Iterable[str]) -> bool:
    return any(rel == r or rel.startswith(r.rstrip("/") + "/") for r in roots)


class PathPolicy:
    """Decides which repo paths the agent may read/write."""

    def __init__(self, host_dir: Path, editable: Iterable[str], readonly: Iterable[str],
                 container_dir: str | None = None):
        self.host_dir = host_dir
        self.editable = tuple(editable)
        self.readonly = tuple(readonly)
        self.container_dir = container_dir

    def rel(self, path: str) -> str:
        """Normalizes to a repo-relative posix path; rejects anything outside the repo."""
        if self.container_dir and path.startswith(self.container_dir):   # '/workspace/repo/x.py'
            path = path[len(self.container_dir):].lstrip("/") or "."
        p = (self.host_dir / path).resolve()                              # also resolves symlinks
        try:
            return p.relative_to(self.host_dir).as_posix()
        except ValueError:
            raise SandboxError(f"Path outside the repository: {path}")

    def read(self, path: str) -> Path:
        rel = self.rel(path)
        if rel != "." and not is_under(rel, [*self.editable, *self.readonly]):
            raise SandboxError(f"Reading not permitted: {path}")
        return self.host_dir / rel

    def write(self, path: str) -> Path:
        rel = self.rel(path)
        if is_under(rel, self.readonly) or not is_under(rel, self.editable):
            raise SandboxError(f"Writing not permitted: {path}")
        return self.host_dir / rel

    def listable(self, rel: str) -> bool:
        """Readable, or a parent directory of something readable (so it can be traversed)."""
        roots = [*self.editable, *self.readonly]
        return rel == "." or is_under(rel, roots) or any(is_under(r, (rel,)) for r in roots)