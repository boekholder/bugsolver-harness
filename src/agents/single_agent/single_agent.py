from __future__ import annotations
from dataclasses import dataclass, replace
from typing import TypedDict, Annotated
import operator, time

from langchain_core.messages import SystemMessage, HumanMessage, BaseMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.constants import END, START
from langgraph.errors import GraphRecursionError
from langgraph.graph import add_messages, StateGraph
from pydantic import ValidationError

from agents.single_agent.prompts import PROMPTS
from agents.tool_calls import ToolExecutor, ensure_call_ids, to_wire
from inference.llm import load_profile, get_llm
from tasks.task import TaskProblem, TaskBudget
from tracing.trace import TraceRecorder

PROMPT = "strict"           # key of PROMPTS, stored in the run record

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    model_calls: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]
    started_at: float
    status: str          # running | submitted | no_tool_call | budget_exceeded:<what> | recursion_limit
    summary: str


@dataclass
class AgentResult:
    """Outcome of a run. Calls and tokens are counted by the TraceRecorder, which also has them
    if the run crashes."""
    status: str
    summary: str = ""


class ReActAgent:
    ROLE = "main"               # `agent` field of the trace events

    def __init__(self, profile: str | None = None, seed_offset: int = 0, seed: int | None = None):
        """`seed` replaces the profile's seed, `seed_offset` varies it between repetitions."""
        p = load_profile(profile)
        base = p.seed if seed is None else seed
        self.profile = p if base is None else replace(p, seed=base + seed_offset)
        self.llm = get_llm(self.profile)

    def describe(self) -> dict:
        p = self.profile
        return {"agent": "react-single-graph", "profile": p.name, "model": p.model,
                "prompt": PROMPT, "temperature": p.temperature, "seed": p.seed}

    # ---------- Graph ----------
    @staticmethod
    def _exceeded(s: AgentState, b: TaskBudget) -> str | None:
        if s["model_calls"] >= min(b.max_model_calls, b.max_steps):
            return "model_calls"
        if s["tool_calls"] >= b.max_tool_calls:
            return "tool_calls"
        if s["input_tokens"] + s["output_tokens"] >= b.max_tokens:
            return "tokens"
        if time.time() - s["started_at"] >= b.timeout_s:
            return "timeout"
        return None

    def _build_graph(self, tools: list[BaseTool], budget: TaskBudget, trace: TraceRecorder):
        llm = self.llm.bind_tools(tools)
        #TODO: this probably needs better handling
        max_chars = budget.max_content_tokens * 4     # assumption: per-observation limit, ~4 chars/token
        executor = ToolExecutor(tools, trace, self.ROLE, max_chars)

        def agent_node(state: AgentState, config: RunnableConfig):
            if reason := self._exceeded(state, budget):
                return {"status": f"budget_exceeded:{reason}"}
            t0 = trace.now()
            try:
                ai: AIMessage = llm.invoke(to_wire(state["messages"]), config)
            except ValidationError as e:
                # LangChain rejects the whole message if tool arguments are valid JSON, but no
                # object (e.g. a list): there is no message or call id to answer
                trace.model_call(self.ROLE, t0, n_invalid=1, error=f"{type(e).__name__}: {e}")
                obs = "Error: malformed tool call, the arguments must be a JSON object."
                trace.tool_call(self.ROLE, trace.now(), tool="unknown", args={},
                                outcome="malformed", obs=obs)
                return {"messages": [HumanMessage(obs)], "model_calls": 1, "tool_calls": 1}
            except BaseException as e:
                trace.model_call(self.ROLE, t0, error=f"{type(e).__name__}: {e}")
                raise
            ai = ensure_call_ids(ai)
            usage = ai.usage_metadata or {}
            tok_in, tok_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            trace.model_call(self.ROLE, t0, tok_in=tok_in, tok_out=tok_out,
                             n_tool_calls=len(ai.tool_calls), n_invalid=len(ai.invalid_tool_calls))
            update = {"messages": [ai], "model_calls": 1,
                      "input_tokens": tok_in, "output_tokens": tok_out}
            print(state["messages"][-1].id)
            if not ai.tool_calls and not ai.invalid_tool_calls:
                update |= {"status": "no_tool_call", "summary": str(ai.text)}
            return update

        def tools_node(state: AgentState, config: RunnableConfig):
            last_msg = state["messages"][-1]
            if not isinstance(last_msg, AIMessage):
                return {"status": "running"}

            msgs = [executor.reject(call).message for call in last_msg.invalid_tool_calls]
            status, summary = "running", ""
            for call in last_msg.tool_calls:
                res = executor.run(call, config)
                msgs.append(res.message)
                if call["name"] == "submit" and res.ok:
                    status, summary = "submitted", call["args"]["summary"]
                    break
            return {"messages": msgs, "tool_calls": len(msgs), "status": status, "summary": summary}

        def route(next_node: str):
            return lambda s: END if s["status"] != "running" else next_node

        g = StateGraph(AgentState)
        g.add_node("agent", agent_node)
        g.add_node("tools", tools_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route("tools"), {"tools": "tools", END: END})
        g.add_conditional_edges("tools", route("agent"), {"agent": "agent", END: END})
        return g.compile()

    # ---------- Run ----------
    def run(self, problem: TaskProblem, tools: list[BaseTool], budget: TaskBudget,
            trace: TraceRecorder, config: RunnableConfig | None = None,
            exclude: set[str] | frozenset[str] = frozenset()) -> AgentResult:
        graph = self._build_graph(tools, budget, trace)

        messages: list[BaseMessage] = [
            SystemMessage(PROMPTS[PROMPT]),
            HumanMessage(problem.to_markdown(exclude=exclude)),
        ]

        init: AgentState = {
            "messages": messages,
            "model_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "started_at": time.time(), "status": "running", "summary": "",
        }

        cfg: RunnableConfig = {
            **(config or {}),
            "recursion_limit": (config or {}).get("recursion_limit", 2 * budget.max_steps + 10),
        }
        try:
            s = graph.invoke(init, cfg)
        except GraphRecursionError:
            return AgentResult(status="recursion_limit")
        return AgentResult(status=s["status"], summary=s["summary"])
