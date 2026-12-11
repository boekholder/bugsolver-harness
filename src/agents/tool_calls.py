"""Tool-call handling shared by all agent architectures."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from tools.outcome import ToolOutcome
from tracing.trace import TraceRecorder

RAW_ARGS = "_raw"               # trace args key for arguments that could not be parsed


@dataclass
class CallResult:
    message: ToolMessage
    ok: bool


def ensure_call_ids(ai: AIMessage) -> AIMessage:
    """Fills in missing call ids (some local servers omit them) and names."""
    def fix(call: dict) -> dict:
        return {**call, "id": call["id"] or f"call_{uuid.uuid4().hex}",
                "name": call["name"] or "unknown"}
    return ai.model_copy(update={"tool_calls": [fix(c) for c in ai.tool_calls],
                                 "invalid_tool_calls": [fix(c) for c in ai.invalid_tool_calls]})


def to_wire(messages: list[BaseMessage]) -> list[BaseMessage]:
    """History as sent to the model. Unparsable calls would be sent back verbatim, and servers
    that parse the arguments of past calls reject the whole request. They are sent with empty
    arguments instead; the error answer that follows quotes the original."""
    out = []
    for m in messages:
        if isinstance(m, AIMessage) and m.invalid_tool_calls:
            calls = [{"name": c["name"], "args": {}, "id": c["id"], "type": "tool_call"}
                     for c in m.invalid_tool_calls]
            m = m.model_copy(update={"tool_calls": [*m.tool_calls, *calls], "invalid_tool_calls": []})
        out.append(m)
    return out


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n[... {len(text) - max_chars} chars truncated ...]\n" + text[-half:]


class ToolExecutor:
    """Runs the tool calls of one agent role and records each of them. Never raises for a bad
    call: the model gets the error as an observation."""

    def __init__(self, tools: list[BaseTool], trace: TraceRecorder, agent: str, max_obs_chars: int):
        self.tools = {t.name: t for t in tools}
        self.trace, self.agent, self.max_obs_chars = trace, agent, max_obs_chars

    def run(self, call: dict, config: RunnableConfig | None = None) -> CallResult:
        t0 = self.trace.now()
        obs, result = self._invoke(call, config)
        return self._finish(t0, call, call["args"], obs, result)

    def reject(self, call: dict) -> CallResult:
        """Answers an entry of `AIMessage.invalid_tool_calls`."""
        raw = call["args"] or ""
        obs = f"Error: malformed tool call, the arguments are not valid JSON: {truncate(raw, 300)}"
        return self._finish(self.trace.now(), call, {RAW_ARGS: raw}, obs, ToolOutcome("malformed"))

    def _invoke(self, call: dict, config: RunnableConfig | None) -> tuple[str, ToolOutcome]:
        tool = self.tools.get(call["name"])
        if tool is None:
            return (f"Error: unknown tool '{call['name']}'. Available: {', '.join(self.tools)}",
                    ToolOutcome("malformed"))
        try:
            msg = tool.invoke({**call, "type": "tool_call"}, config)
        except ValidationError as e:        # schema violation; tools catch errors of their own body
            problems = "; ".join(f"{'.'.join(map(str, p['loc']))}: {p['msg']}" for p in e.errors())
            return (f"Error: invalid arguments for {call['name']}: {problems}",
                    ToolOutcome("malformed"))
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}", ToolOutcome("tool_error")
        result = msg.artifact if isinstance(msg.artifact, ToolOutcome) else ToolOutcome("ok")
        return str(msg.content), result

    def _finish(self, t0: float, call: dict, args: dict, obs: str, result: ToolOutcome) -> CallResult:
        self.trace.tool_call(self.agent, t0, tool=call["name"], args=args, outcome=result.outcome,
                             obs=obs, tests=result.tests)
        return CallResult(
            ToolMessage(content=truncate(obs, self.max_obs_chars), tool_call_id=call["id"]),
            ok=result.outcome == "ok")
