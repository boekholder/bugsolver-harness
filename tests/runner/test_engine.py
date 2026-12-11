"""Engine: run folders and eval status. Real git workspaces; container and agent are faked."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import runner.engine as engine_module
from agents.single_agent.single_agent import AgentResult
from repository.repo_config import DockerConfig, RepoConfig, TestRunnerConfig
from runner.engine import Engine
from sandbox.docker_sandbox import ExecResult, Sandbox
from sandbox.git_util import git
from sandbox.test_report import parse_junit

PATCH = "diff --git a/{f} b/{f}\n--- a/{f}\n+++ b/{f}\n@@ -1 +1 @@\n-{a}\n+{b}\n"


def report(exit_code: int, **cases: str) -> ExecResult:
    """Test run with a JUnit report; cases: name -> passed | failure."""
    body = "".join(f"<testcase classname='t' name='{n}'>{'' if s == 'passed' else f'<{s}/>'}</testcase>"
                   for n, s in cases.items())
    xml = f"<testsuite>{body}</testsuite>".encode()
    return ExecResult(exit_code, "raw", parse_junit([xml]), [xml])


ALL_PASS = report(0, a="passed", b="passed")
ONE_FAILS = report(1, a="passed", b="failure")
NOTHING_RAN = ExecResult(4, "usage error", parse_junit([]))
COLLECTION_ERROR = report(2, collect="error")


class FakeSandbox(Sandbox):
    evals: list = []                # results of run_evaluation; exceptions are raised
    seen: list = []                 # content of src/app.txt at evaluation time

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def run_evaluation(self):
        FakeSandbox.seen.append((self.host_dir / "src/app.txt").read_text().strip())
        r = FakeSandbox.evals.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


class FakeAgent:
    """Records two events, edits a file through the tools, then ends as told."""
    def __init__(self, end):
        self.end = end

    def describe(self):
        return {"agent": "fake"}

    def run(self, problem, tools, budget, trace, config=None):
        trace.model_call("main", trace.now(), tok_in=7, tok_out=3, n_tool_calls=1)
        {t.name: t for t in tools}["edit_file"].invoke(
            {"path": "src/app.txt", "old": "bug", "new": "agent"})
        trace.tool_call("main", trace.now(), tool="edit_file", args={}, outcome="ok", obs="OK")
        if isinstance(self.end, BaseException):
            raise self.end
        return AgentResult(self.end, "summary")


@pytest.fixture
def make_engine(tmp_path, monkeypatch):
    src = tmp_path / "origin"
    for f, text in {"src/app.txt": "orig\n", "tests/t.txt": "old\n"}.items():
        (src / f).parent.mkdir(parents=True, exist_ok=True)
        (src / f).write_bytes(text.encode())
    for args in (["init", "-q"], ["config", "core.autocrlf", "false"], ["config", "user.name", "t"],
                 ["config", "user.email", "t@localhost"], ["add", "-A"], ["commit", "-qm", "base"]):
        git(*args, cwd=src)
    commit = git("rev-parse", "HEAD", cwd=src).strip()

    patches = {}
    for name, f, a, b in [("setup", "src/app.txt", "orig", "bug"), ("gold", "src/app.txt", "bug", "gold"),
                          ("test", "tests/t.txt", "old", "new")]:
        patches[f"{name}_patch"] = tmp_path / f"{name}.patch"
        patches[f"{name}_patch"].write_bytes(PATCH.format(f=f, a=a, b=b).encode())

    runner = TestRunnerConfig(name="unit", description="", command=["x"], target_args=None,
                              test_args=None, timeout_s=1, cwd="demo", scope="tests")
    repo = RepoConfig(id="demo", url=str(src), default_branch="main",
                      docker=DockerConfig("Dockerfile", ".", "demo:test"), test_runners=(runner,),
                      source_paths=("src",), test_paths=("tests",), editable_paths=("src", "tests"))
    task = SimpleNamespace(
        id="task-1", repo_id="demo", problem=None, budget=None, test_runner=None,
        metadata=SimpleNamespace(base_commit=commit, tags=[]), patches=SimpleNamespace(**patches),
        evaluation=SimpleNamespace(test_runner="unit", fail_to_pass_tests=["a"], pass_to_pass_tests=["b"]))

    engine_globals = vars(engine_module)
    monkeypatch.setitem(engine_globals, "Sandbox", FakeSandbox)
    monkeypatch.setitem(engine_globals, "DockerManager", lambda root: None)
    monkeypatch.setitem(engine_globals, "CallbackHandler", lambda: None)

    def make(*evals, end="submitted", keep="never", factory=None):
        FakeSandbox.evals, FakeSandbox.seen = list(evals), []
        e = Engine({"demo": repo}, tmp_path, tmp_path / "runs", factory or (lambda rep: FakeAgent(end)), keep=keep)
        return e, task
    return make


def run_dir(engine, rep="01"):
    return engine.run_path / "task-1" / rep


def stored(engine, rep="01"):
    return json.loads((run_dir(engine, rep) / "record.json").read_text(encoding="utf-8"))


def trace_kinds(engine):
    lines = (run_dir(engine) / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l)["kind"] for l in lines]


def test_run_folder(make_engine):
    e, task = make_engine(ALL_PASS)
    rec = e.run_task(task)
    files = sorted(p.relative_to(run_dir(e)).as_posix() for p in run_dir(e).rglob("*") if p.is_file())
    assert files == ["eval/eval-target.log", "eval/eval-target.xml", "patches/other.diff",
                     "patches/source.diff", "patches/test.diff", "record.json", "trace.jsonl"]
    assert "+agent" in (run_dir(e) / "patches/source.diff").read_text()
    assert FakeSandbox.seen == ["agent"]                        # evaluated with the agent's patch
    assert stored(e) == rec
    assert rec["run_id"] == e.run_id and rec["repetition"] == 1
    assert (rec["status"], rec["summary"]) == ("submitted", "summary")
    assert (rec["eval_status"], rec["resolved"]) == ("ok", True)
    assert (rec["steps"], rec["tool_calls"], rec["input_tokens"], rec["output_tokens"]) == (1, 1, 7, 3)


class TestAbort:
    def test_agent_error_keeps_trace_and_patches(self, make_engine):
        e, task = make_engine(end=ConnectionError("llm gone"))
        rec = e.run_task(task)
        assert stored(e) == rec
        assert (rec["status"], rec["error"]) == ("error", "ConnectionError: llm gone")
        assert (rec["eval_status"], rec["resolved"]) == (None, None)
        assert rec["input_tokens"] == 7
        assert trace_kinds(e) == ["model_call", "tool_call"]
        assert "+agent" in (run_dir(e) / "patches/source.diff").read_text()

    def test_keyboard_interrupt(self, make_engine):
        e, task = make_engine(end=KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            e.run_task(task)
        assert stored(e)["status"] == "aborted"
        assert trace_kinds(e) == ["model_call", "tool_call"]

    def test_record_exists_while_running(self, make_engine):
        seen = []

        class Spy(FakeAgent):
            def run(self, *a, **kw):
                seen.append(stored(e)["status"])
                return super().run(*a, **kw)

        e, task = make_engine(ALL_PASS, factory=lambda rep: Spy("submitted"))
        e.run_task(task)
        assert seen == ["running"]

    def test_setup_error(self, make_engine):
        e, task = make_engine()
        task.metadata.base_commit = "0" * 40
        rec = e.run_task(task)
        assert rec["status"] == "error" and stored(e) == rec


class TestEvalStatus:
    @pytest.mark.parametrize("evals, status, resolved", [
        ([ALL_PASS], "ok", True),
        ([ONE_FAILS], "ok", False),
        ([NOTHING_RAN, ALL_PASS], "ok", False),         # gold runs: the agent broke the code
        ([COLLECTION_ERROR, ALL_PASS], "ok", False),    # e.g. syntax error in the agent's patch
        ([NOTHING_RAN, NOTHING_RAN], "invalid", None),  # e.g. wrong test ids in task.yaml
        ([report(0, a="passed"), report(0, a="passed")], "invalid", None),  # test silently missing
        ([ExecResult(0, "ok")], "ok", True),            # runner without report config
        ([RuntimeError("docker")], "invalid", None),
        ([NOTHING_RAN, RuntimeError("docker")], "invalid", None),
    ])
    def test_status(self, make_engine, evals, status, resolved):
        e, task = make_engine(*evals)
        rec = e.run_task(task)
        assert (rec["eval_status"], rec["resolved"]) == (status, resolved)
        assert rec["status"] == "submitted"             # independent of the evaluation
        assert FakeSandbox.evals == []                  # no superfluous test runs

    def test_gold_control_runs_gold_patch_once_per_task(self, make_engine):
        e, task = make_engine(NOTHING_RAN, ALL_PASS, NOTHING_RAN)
        e.run_all([task], repetitions=2)
        assert FakeSandbox.seen == ["agent", "gold", "agent"]
        assert (run_dir(e) / "eval/gold-control.xml").exists()


class TestRepetitions:
    def test_separate_folders_and_results(self, make_engine):
        reps = []
        e, task = make_engine(ALL_PASS, ONE_FAILS,
                              factory=lambda rep: reps.append(rep) or FakeAgent("submitted"))
        e.run_all([task], repetitions=2)
        assert reps == [1, 2]
        assert [stored(e, r)["resolved"] for r in ("01", "02")] == [True, False]
        lines = (e.run_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(l)["repetition"] for l in lines] == [1, 2]

    def test_never_overwrites(self, make_engine):
        e, task = make_engine(ALL_PASS)
        e.run_task(task)
        with pytest.raises(FileExistsError):
            e.run_task(task)

    def test_kept_workspaces_do_not_collide(self, make_engine):
        e, task = make_engine(ONE_FAILS, ONE_FAILS, keep="on_failure")
        e.run_all([task], repetitions=2)
        for rep in ("01", "02"):
            assert (run_dir(e, rep) / "workspace/agent/demo/src/app.txt").read_text().strip() == "agent"
            assert (run_dir(e, rep) / "workspace/eval-target/demo").is_dir()

    def test_run_ids_differ(self, make_engine):
        assert make_engine()[0].run_id != make_engine()[0].run_id
