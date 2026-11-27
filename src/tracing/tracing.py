from __future__ import annotations
from dotenv import load_dotenv
from ..inference.llm import ResolvedProfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

from langfuse import get_client
from langfuse.langchain import CallbackHandler

def trace_config(profile: ResolvedProfile, *, session_id: str | None = None, **extra) -> dict:
    """RunnableConfig for graph.invoke / agent.invoke."""
    return {
        "callbacks": [CallbackHandler()],
        "metadata": {
            "langfuse_session_id": session_id,
            "langfuse_tags": [profile.name, profile.provider],
            "model": profile.model,
            **extra,
        },
    }


def flush() -> None:
    get_client().flush()

def shutdown() -> None:
    get_client().shutdown()