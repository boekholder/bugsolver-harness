"""Diff parsing, against diffs made by git itself."""
from __future__ import annotations

import pytest

from evaluation.patch import parse_patch
from sandbox.git_util import git

TEN = "".join(f"line {i}\n" for i in range(1, 11))


@pytest.fixture
def diff(tmp_path):
    """diff(before, after) -> parsed `git diff`, as made by Workspace.get_agent_patches"""
    def write(files):
        for old in tmp_path.rglob("*"):
            if old.is_file() and ".git" not in old.parts:
                old.unlink()
        for name, content in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_bytes(content if isinstance(content, bytes) else content.encode())
        git("add", "-A", cwd=tmp_path)

    def make(before, after):
        git("init", "-q", cwd=tmp_path)
        for k, v in {"core.autocrlf": "false", "user.name": "t", "user.email": "t@localhost"}.items():
            git("config", k, v, cwd=tmp_path)
        write(before)
        git("commit", "-qm", "x", "--allow-empty", cwd=tmp_path)
        write(after)
        return parse_patch(git("diff", "--cached", "--binary", "HEAD", cwd=tmp_path))
    return make


def test_empty():
    assert parse_patch("") == []


def test_replaced_line(diff):
    [f] = diff({"a.x": TEN}, {"a.x": TEN.replace("line 5\n", "new\nnew2\n")})
    assert (f.paths, f.status, f.added, f.removed, f.changed) == ({"a.x"}, "M", 2, 1, 3)
    assert f.old_lines == {5}


def test_insertion_touches_both_neighbours(diff):
    [f] = diff({"a.x": TEN}, {"a.x": TEN.replace("line 5\n", "line 5\nnew\n")})
    assert f.old_lines == {5, 6}


def test_several_hunks_and_files(diff):
    text = "".join(f"line {i}\n" for i in range(1, 51))
    fs = diff({"a.x": text, "b.x": TEN},
              {"a.x": text.replace("line 3\n", "").replace("line 40\n", "new\n"), "b.x": TEN + "end\n"})
    assert [f.new_path for f in fs] == ["a.x", "b.x"]
    assert fs[0].old_lines == {3, 40}
    assert (fs[1].added, fs[1].removed) == (1, 0)


def test_content_that_looks_like_a_header(diff):
    body = "-- a/x\n++ b/x\ndiff --git a/y b/y\n"
    [f] = diff({"a.x": TEN + body}, {"a.x": TEN})
    assert (f.new_path, f.removed) == ("a.x", 3)
    [f] = diff({"a.x": TEN}, {"a.x": TEN + body})
    assert f.added == 3


def test_missing_newline_at_eof(diff):
    [f] = diff({"a.x": "one\ntwo"}, {"a.x": "one\nTWO"})
    assert (f.added, f.removed, f.old_lines) == (1, 1, {2})


def test_append_after_last_line_without_newline(diff):
    """git removes and re-adds the old last line; only the appended lines count."""
    [f] = diff({"a.x": "one\ntwo"}, {"a.x": "one\ntwo\nthree\nfour\n"})
    assert (f.added, f.removed, f.old_lines) == (2, 0, {2, 3})


def test_append_without_newline_at_the_end(diff):
    [f] = diff({"a.x": "one\ntwo"}, {"a.x": "one\ntwo\nthree"})
    assert (f.added, f.removed, f.old_lines) == (1, 0, {2, 3})


def test_insert_before_last_line_without_newline(diff):
    [f] = diff({"a.x": TEN + "last"}, {"a.x": TEN + "new\nlast\n"})
    assert (f.added, f.removed, f.old_lines) == (1, 0, {10, 11})


def test_replace_last_line_without_newline_and_append(diff):
    [f] = diff({"a.x": "one\ntwo"}, {"a.x": "one\nTWO\nthree\n"})
    assert (f.added, f.removed, f.old_lines) == (2, 1, {2})


def test_remove_line_before_last_line_without_newline(diff):
    [f] = diff({"a.x": "one\ntwo\nthree"}, {"a.x": "one\nthree\n"})
    assert (f.added, f.removed, f.old_lines) == (0, 1, {2})


def test_new_and_deleted(diff):
    fs = {f.new_path: f for f in diff({"old.x": TEN}, {"new.x": "other\n", "empty.x": ""})}
    assert {p: f.status for p, f in fs.items()} == {"old.x": "D", "new.x": "A", "empty.x": "A"}
    assert (fs["old.x"].removed, fs["new.x"].added) == (10, 1)


def test_rename(diff):
    [f] = diff({"old.x": TEN}, {"dir/new.x": TEN})
    assert (f.status, f.old_path, f.new_path, f.changed) == ("R", "old.x", "dir/new.x", 0)


@pytest.mark.parametrize("name", ["with space.x", "ä/ö.x"])
def test_special_paths(diff, name):
    [f] = diff({name: TEN}, {name: TEN + "x\n"})
    assert f.paths == {name}


def test_binary(diff):
    [f] = diff({"a.bin": bytes(range(256))}, {"a.bin": bytes(range(255, -1, -1))})
    assert (f.new_path, f.status, f.changed) == ("a.bin", "M", 0)
