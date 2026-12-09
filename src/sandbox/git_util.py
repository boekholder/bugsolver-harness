from __future__ import annotations

import os
import subprocess
from pathlib import Path

AGENT_REF = "agent"


class GitError(RuntimeError):
    pass


def git(*args: str, cwd: Path, git_dir: Path | None = None,
        ok_codes: tuple[int, ...] = (0,)) -> str:
    """Runs git and returns stdout. `ok_codes` lists exit codes that are not errors
    (e.g. (0, 1) for `git grep`, where 1 means "no matches").

    With `git_dir`, `cwd` is the work tree and the repository lives at `git_dir`. Workspaces
    use this to keep their git dir outside the container bind mount: code running in the
    container cannot alter git config, hooks or refs that the host later acts on, and any
    `.git` it creates in the work tree is ignored."""
    prefix = [f"--git-dir={git_dir}", f"--work-tree={cwd}"] if git_dir else []
    r = subprocess.run(["git", *prefix, *args], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace",
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                       stdin=subprocess.DEVNULL,
                       timeout=120)
    if r.returncode not in ok_codes:
        raise GitError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def visible_files(cwd: Path, *pathspecs: str, git_dir: Path | None = None) -> list[str]:
    """Tracked + untracked, non-ignored files (repo-relative, posix). Honors .gitignore."""
    out = git("ls-files", "-z", "--cached", "--others", "--exclude-standard",
              "--", *pathspecs, cwd=cwd, git_dir=git_dir)
    files = dict.fromkeys(f for f in out.split("\0") if f)     # dedupe, keep order
    return [f for f in files if (cwd / f).exists()]            # drop tracked-but-deleted


def grep(pattern: str, pathspecs: list[str], cwd: Path, ignore_case: bool = False,
         git_dir: Path | None = None) -> list[str]:
    """`git grep` over tracked + untracked (non-ignored) text files -> 'file:line:content'."""
    cmd = ["grep", "--no-color", "-I", "-n", "-E", "--untracked"]
    if ignore_case:
        cmd.append("-i")
    cmd += ["-e", pattern, "--", *pathspecs]
    return git(*cmd, cwd=cwd, git_dir=git_dir, ok_codes=(0, 1)).splitlines()