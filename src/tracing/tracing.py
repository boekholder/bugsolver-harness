from __future__ import annotations
from dotenv import load_dotenv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig


from langfuse import get_client
from langfuse.langchain import CallbackHandler

def trace_config(run_name: str, session_id: str, task_id: str, tags: list[str]) -> RunnableConfig:
    """RunnableConfig for graph.invoke / agent.invoke."""
    callbacks: list[BaseCallbackHandler] = [CallbackHandler()]
    return {
        "callbacks": callbacks,
        "run_name": run_name,
        "metadata": {
            "langfuse_session_id": session_id,
            "langfuse_tags": tags,
            "task_id": task_id,
        }
    }

def flush() -> None:
    get_client().flush()

def shutdown() -> None:
    get_client().shutdown()
