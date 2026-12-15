"""Agent loop and trace events: scripted model, real tools on a Sandbox without Docker."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai.chat_models.base import _convert_dict_to_message

from agents.single_agent.single_agent import ReActAgent
from agents.tool_calls import ToolExecutor, to_wire
from sandbox.docker_sandbox import ExecResult
from tasks.task import TaskBudget, TaskProblem
from tools.tools import build_tools
from tracing.trace import TraceRecorder

PROBLEM = TaskProblem(error_desc="bug", actual_behavior="a", expected_behavior="b")


def ai(*calls, tokens=(10, 5)) -> AIMessage:
    """Model response as LangChain builds it from an OpenAI-compatible server's answer.
    `calls`: (tool name, raw argument string)."""
    raw = [{"id": f"id{i}", "type": "function", "function": {"name": n, "arguments": a}}
           for i, (n, a) in enumerate(calls)]
    msg = _convert_dict_to_message({"role": "assistant", "content": "text", "tool_calls": raw})
    msg.usage_metadata = {"input_tokens": tokens[0], "output_tokens": tokens[1],
                          "total_tokens": sum(tokens)}
    return msg


SUBMIT = ("submit", '{"summary": "done"}')


class FakeLLM:
    """Responses: AIMessages, exceptions, or callables producing either."""
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, config=None):
        self.requests.append(messages)
        r = self.responses.pop(0)
        r = r() if callable(r) else r
        if isinstance(r, BaseException):
            raise r
        return r


@pytest.fixture
def run(sandbox, tmp_path):
    """run(*responses) -> (result or exception, trace events, llm, totals)"""
    def _run(*responses, **budget):
        agent = ReActAgent.__new__(ReActAgent)          # no profile / endpoint needed
        agent.llm = FakeLLM(*responses)
        b = dict(max_steps=10, max_tokens=10**6, timeout_s=60, max_model_calls=10,
                 max_tool_calls=20, max_content_tokens=1000, max_retries=0) | budget
        path = tmp_path / "trace.jsonl"
        with TraceRecorder(path) as trace:
            try:
                result = agent.run(PROBLEM, build_tools(sandbox), TaskBudget(**b), trace)
            except BaseException as e:
                result = e
            # read before the recorder is closed: events must be on disk immediately
            events = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        return result, events, agent.llm, trace.totals
    return _run


def test_trace_schema(run):
    result, events, _, totals = run(ai(("list_dir", "{}")), ai(SUBMIT))
    assert (result.status, result.summary) == ("submitted", "done")
    assert [(e["seq"], e["agent"], e["kind"]) for e in events] == [
        (0, "main", "model_call"), (1, "main", "tool_call"),
        (2, "main", "model_call"), (3, "main", "tool_call")]
    assert set(events[0]) == {"seq", "agent", "kind", "t0", "dur_s", "tok_in", "tok_out",
                              "n_tool_calls", "n_invalid"}
    assert set(events[1]) == {"seq", "agent", "kind", "t0", "dur_s", "tool", "args",
                              "outcome", "obs_preview"}
    assert (events[0]["tok_in"], events[0]["tok_out"], events[0]["n_tool_calls"]) == (10, 5, 1)
    assert [e["t0"] for e in events] == sorted(e["t0"] for e in events)
    assert vars(totals) == {"model_calls": 2, "tool_calls": 2, "input_tokens": 20, "output_tokens": 10}


class TestOutcomes:
    @pytest.mark.parametrize("call, outcome, obs", [
        (("read_file", '{"path": "src/app.py"}'), "ok", "[src/app.py"),
        (("read_file", '{"path": "secret/key.txt"}'), "tool_error", "Sandbox-Error:"),
        (("edit_file", '{"path": "src/app.py", "old": "nope", "new": "x"}'), "tool_error", "Error:"),
        (("read_file", "{}"), "malformed", "Error: invalid arguments for read_file: path:"),
        (("no_such_tool", "{}"), "malformed", "Error: unknown tool 'no_such_tool'"),
        (("read_file", '{"path": '), "malformed", "Error: malformed tool call"),
    ])
    def test_outcome(self, run, call, outcome, obs):
        result, events, llm, _ = run(ai(call), ai(SUBMIT))
        assert result.status == "submitted"                     # a bad call never ends the run
        assert events[1]["outcome"] == outcome
        assert events[1]["obs_preview"].startswith(obs)
        answer = llm.requests[1][-1]                            # the model sees the error
        assert isinstance(answer, ToolMessage) and answer.content.startswith(obs)

    def test_failing_tests_are_ok(self, run, junit_sandbox, tmp_path):
        sb = junit_sandbox()
        sb.read_container_files = lambda _: {"r.xml": (
            b"<testsuite><testcase classname='t' name='a'/>"
            b"<testcase classname='t' name='b'><failure message='x'/></testcase></testsuite>")}
        with TraceRecorder(tmp_path / "t.jsonl") as trace:
            ToolExecutor(build_tools(sb), trace, "tester", 1000).run(
                {"name": "run_tests", "args": {}, "id": "1"})
        event = json.loads((tmp_path / "t.jsonl").read_text())
        assert (event["agent"], event["outcome"]) == ("tester", "ok")
        assert event["tests"] == {"exit": 1, "passed": 1, "failed": 1, "errors": 0,
                                  "failed_ids": ["t::b"]}

    def test_tests_without_report(self, run, sandbox):
        sandbox.exec.result = ExecResult(2, "crash")
        _, events, _, _ = run(ai(("run_tests", "{}")), ai(SUBMIT))
        assert events[1]["outcome"] == "ok" and events[1]["tests"] == {"exit": 2}


class TestMalformedCalls:
    def test_counted_and_budgeted(self, run):
        bad = ("read_file", '{"path": ')
        result, events, _, totals = run(ai(bad, ("list_dir", "{}")), ai(SUBMIT))
        assert (events[0]["n_tool_calls"], events[0]["n_invalid"]) == (1, 1)
        assert events[1]["args"] == {"_raw": '{"path": '}
        assert totals.tool_calls == 3

    def test_endless_malformed_calls_hit_the_budget(self, run):
        result, _, _, _ = run(*[ai(("read_file", "{")) for _ in range(5)], max_model_calls=3)
        assert result.status == "budget_exceeded:model_calls"

    def test_history_sent_to_model_is_valid(self, run):
        _, _, llm, _ = run(ai(("read_file", '{"path": ')), ai(SUBMIT))
        sent = [m for m in llm.requests[1] if isinstance(m, AIMessage)][0]
        assert sent.invalid_tool_calls == []
        assert [(c["name"], c["args"], c["id"]) for c in sent.tool_calls] == [("read_file", {}, "id0")]

    def test_to_wire_keeps_original(self):
        msg = ai(("read_file", "{"))
        to_wire([msg])
        assert msg.invalid_tool_calls and not msg.tool_calls

    def test_arguments_that_are_no_object(self, run):
        """LangChain raises on these instead of reporting an invalid tool call."""
        result, events, llm, _ = run(lambda: ai(("read_file", "[1]")), ai(SUBMIT))
        assert result.status == "submitted"
        assert events[0]["n_invalid"] == 1 and events[1]["outcome"] == "malformed"
        assert isinstance(llm.requests[1][-1], HumanMessage)


class TestSubmit:
    @pytest.mark.parametrize("args", ["{}", '{"summary": null}', '{"text": "x"}'])
    def test_invalid_submit_does_not_end_or_crash(self, run, args):
        result, events, _, _ = run(ai(("submit", args)), ai(SUBMIT))
        assert (result.status, result.summary) == ("submitted", "done")
        assert [e["outcome"] for e in events if e["kind"] == "tool_call"] == ["malformed", "ok"]

    def test_no_tool_call_still_ends(self, run):
        result, _, _, _ = run(ai())
        assert (result.status, result.summary) == ("no_tool_call", "text")


class TestAbort:
    def test_trace_survives_model_failure(self, run):
        result, events, _, totals = run(ai(("list_dir", "{}")), TimeoutError("server gone"))
        assert isinstance(result, TimeoutError)
        assert [e["kind"] for e in events] == ["model_call", "tool_call", "model_call"]
        assert events[2]["error"] == "TimeoutError: server gone"
        assert totals.model_calls == 2 and totals.input_tokens == 10

    def test_recursion_limit_keeps_trace(self, run, monkeypatch):
        # budget larger than the recursion limit derived from max_steps cannot happen; force it
        monkeypatch.setattr(ReActAgent, "_exceeded", staticmethod(lambda s, b: None))
        result, events, _, totals = run(*[ai(("list_dir", "{}")) for _ in range(20)], max_steps=1)
        assert result.status == "recursion_limit"
        assert len(events) == totals.model_calls + totals.tool_calls > 0


def test_unencodable_model_output(tmp_path):
    with TraceRecorder(tmp_path / "t.jsonl") as trace:
        trace.tool_call("main", trace.now(), tool="x", args={"a": "\udc80ä"}, outcome="ok", obs="")
    assert json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8"))["args"] == {"a": "\udc80ä"}


def test_seed_offset(monkeypatch):
    monkeypatch.setenv("MAC_BASE_URL", "http://localhost:1")
    monkeypatch.setenv("MAC_API_KEY", "x")
    agents = [ReActAgent("qwen_mac", seed_offset=i) for i in range(3)]
    assert [a.describe()["seed"] for a in agents] == [42, 43, 44]
    assert agents[0].describe()["prompt"] == "strict"


def test_seed_replaces_the_profile_seed(monkeypatch):
    monkeypatch.setenv("MAC_BASE_URL", "http://localhost:1")
    monkeypatch.setenv("MAC_API_KEY", "x")
    assert [ReActAgent("qwen_mac", seed_offset=i, seed=100).describe()["seed"] for i in range(2)] == [100, 101]
    assert ReActAgent("qwen_mac", seed=0).describe()["seed"] == 0       # 0 is a seed, not "unset"
