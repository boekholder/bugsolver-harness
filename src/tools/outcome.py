"""Structured result of a tool call, next to the text the model sees.

Tools return it as the `artifact` of their ToolMessage."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# ok:         the tool did its job (failing tests are ok: running them worked)
# tool_error: valid call, rejected or failed inside the tool
# malformed:  unparsable arguments, unknown tool or schema violation
Outcome = Literal["ok", "tool_error", "malformed"]


@dataclass(frozen=True)
class ToolOutcome:
    outcome: Outcome
    tests: dict | None = None           # run_tests only
