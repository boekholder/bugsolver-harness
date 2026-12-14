"""TaskValidator: baseline runs, stored baseline and its staleness. Real git workspaces, fake container."""
from __future__ import annotations

import json

import pytest

import runner.validation as validation_module
from repository.repo_config import DockerConfig, RepoConfig, TestRunnerConfig
from runner.validation import TaskValidator
from sandbox.docker_sandbox import ExecResult, Sandbox
from sandbox.git_util import git
from sandbox.test_report import parse_junit
from tasks.task import _load_task
import run_bench
from tasks.validation import baseline_status, load_baseline

PATCH = "diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-{a}\n+{b}\n"


def report(**cases: str) -> ExecResult:
    body = "".join(f"<testcase classname='t' name='{n}'>{'' if s == 'passed' else f'<{s}/>'}</testcase>"
                   for n, s in cases.items())
    xml = f"<testsuite>{body}</testsuite>".encode()
    return ExecResult(int(any(s != "passed" for s in cases.values())), "raw", parse_junit([xml]), [xml])


class FakeSandbox(Sandbox):
    results: list = []
    calls: list = []                # (method, state of src/app.txt, ids)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def _next(self, method, ids=None):
        FakeSandbox.calls.append((method, (self.host_dir / "src/app.txt").read_text().strip(), ids))
        return FakeSandbox.results.pop(0)

    def run_suite(self, runner_name=None):
        return self._next("suite")

    def run_test_ids(self, ids, runner_name=None):
        return self._next("ids", ids)


TASK_YAML = """\
id: task-1
metadata:
  lang: x
  lang_version: "1"
  base_commit: {commit}
  title: t
  category: c
  difficulty_dimensions: {{dependency_complexity: low, diagnosis_complexity: low, repair_complexity: low,
    locality: low, test_complexity: low, overall_complexity: low}}
problem: {{error_desc: e, actual_behavior: a, expected_behavior: b}}
ground_truth:
  description: d
  root_cause: {{type: t, description: d}}
  locations: []
  expected_files: []
patches: {{setup_patch: setup.patch, test_patch: test.patch, gold_patch: gold.patch}}
budget: {{max_steps: 1, max_tokens: 1, timeout_s: 1, max_model_calls: 1, max_tool_calls: 1,
  max_content_tokens: 1, max_retries: 0}}
evaluation:
  fail_to_pass_tests: [f.x::f]
  pass_to_pass_tests: [f.x::p]
  test_runner: unit

constraints: {{edit_scope: [src], max_changed_src_files: 1, max_changed_src_lines: 1}}
"""

VALID = [report(f="failure", p="passed"),           # base-bug
         report(f="passed", p="passed"),            # base-gold
         report(f="passed"), report(p="passed")]    # select-f2p, select-p2p


@pytest.fixture
def setup(tmp_path, monkeypatch):
    src = tmp_path / "origin"
    for f, text in {"src/app.txt": "orig\n", "tests/t.txt": "old\n"}.items():
        (src / f).parent.mkdir(parents=True, exist_ok=True)
        (src / f).write_bytes(text.encode())
    for args in (["init", "-q"], ["config", "core.autocrlf", "false"], ["config", "user.name", "t"],
                 ["config", "user.email", "t@localhost"], ["add", "-A"], ["commit", "-qm", "base"]):
        git(*args, cwd=src)
    commit = git("rev-parse", "HEAD", cwd=src).strip()

    task_dir = tmp_path / "tasks" / "001"
    task_dir.mkdir(parents=True)
    for name, f, a, b in [("setup", "src/app.txt", "orig", "bug"), ("gold", "src/app.txt", "bug", "gold"),
                          ("test", "tests/t.txt", "old", "new")]:
        (task_dir / f"{name}.patch").write_bytes(PATCH.format(f=f, a=a, b=b).encode())
    (task_dir / "task.yaml").write_bytes(TASK_YAML.format(commit=commit).encode())

    runner = TestRunnerConfig(name="unit", description="", command=["x"], target_args=["{target}"],
                              timeout_s=1, cwd="demo", scope="tests")
    repo = RepoConfig(id="demo", url=str(src), default_branch="main",
                      docker=DockerConfig("Dockerfile", ".", "demo:test"), test_runners=(runner,),
                      source_paths=("src",), test_paths=("tests",), editable_paths=("src", "tests"))
    monkeypatch.setitem(vars(validation_module), "Sandbox", FakeSandbox)
    monkeypatch.setitem(vars(validation_module), "DockerManager", lambda root: None)

    def make(*results):
        FakeSandbox.results, FakeSandbox.calls = list(results), []
        load = lambda: _load_task(task_dir / "task.yaml", repo)
        return TaskValidator({"demo": repo}, tmp_path), load, task_dir, repo
    return make


def test_valid_task(setup):
    validator, load, task_dir, repo = setup(*VALID)
    before = (task_dir / "task.yaml").read_bytes()
    result = validator.validate(load())
    assert result["ok"], result["errors"]
    assert FakeSandbox.calls == [("suite", "bug", None), ("suite", "gold", None),
                                 ("ids", "gold", ["f.x::f"]), ("ids", "gold", ["f.x::p"])]
    assert FakeSandbox.results == []

    files = sorted(p.name for p in (task_dir / "baseline").iterdir())
    assert files == ["base-bug.xml", "base-gold.xml", "validation.json"]
    assert json.loads((task_dir / "baseline/validation.json").read_text()) == result
    assert (result["fail_to_pass_ids"], result["pass_to_pass_ids"]) == (["t::f"], ["t::p"])
    assert load_baseline(load(), repo) == result
    assert (task_dir / "task.yaml").read_bytes() == before        # stays hand-written


def test_cache(setup):
    validator, load, task_dir, repo = setup(*VALID)
    assert validator.cached(load()) is None
    result = validator.validate(load())
    assert validator.cached(load()) == result


@pytest.mark.parametrize("change", [
    lambda d: (d / "gold.patch").write_bytes((d / "gold.patch").read_bytes() + b"\n"),
    lambda d: (d / "task.yaml").write_text((d / "task.yaml").read_text().replace("f.x::p", "f.x::q")),
])
def test_stale_after_input_change(setup, change):
    validator, load, task_dir, repo = setup(*VALID)
    validator.validate(load())
    change(task_dir)
    assert load_baseline(load(), repo) is None


def test_unrelated_task_change_keeps_baseline(setup):
    validator, load, task_dir, repo = setup(*VALID)
    validator.validate(load())
    (task_dir / "task.yaml").write_text((task_dir / "task.yaml").read_text().replace("title: t", "title: u"))
    assert load_baseline(load(), repo) is not None


def test_invalid_task_keeps_everything_for_diagnosis(setup):
    validator, load, task_dir, repo = setup(report(f="passed", p="passed"), *VALID[1:])
    result = validator.validate(load())
    assert not result["ok"]
    assert result["errors"] == ["F2P expected error/failed in base-bug: t::f (passed)"]
    files = sorted(p.name for p in (task_dir / "baseline").iterdir())
    assert files == ["base-bug.log", "base-bug.xml", "base-gold.log", "base-gold.xml",
                     "select-f2p.log", "select-f2p.xml", "select-p2p.log", "select-p2p.xml",
                     "validation.json"]
    assert load_baseline(load(), repo) is None


def test_baseline_status(setup):
    validator, load, task_dir, repo = setup(*VALID, report(f="passed", p="passed"), *VALID[1:])
    assert baseline_status(load(), repo) == ("missing", None)
    validator.validate(load())
    assert baseline_status(load(), repo)[0] == "ok"
    validator.validate(load())                      # second validation fails
    assert baseline_status(load(), repo)[0] == "invalid"
    (task_dir / "gold.patch").write_bytes((task_dir / "gold.patch").read_bytes() + b"\n")
    assert baseline_status(load(), repo)[0] == "stale"


def test_run_bench_warns_about_unvalidated_tasks(setup, capsys):
    validator, load, task_dir, repo = setup(*VALID)
    run_bench.warn_unvalidated([load()], {"demo": repo})
    assert "task-1: missing" in capsys.readouterr().err

    validator.validate(load())
    run_bench.warn_unvalidated([load()], {"demo": repo})
    assert capsys.readouterr().err == ""
