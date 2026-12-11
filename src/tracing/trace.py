"""Run trace: one JSON object per line, written while the run is in progress.

Same schema for every agent architecture; `agent` is the role that caused the event:
  {"seq", "agent", "kind": "model_call", "t0", "dur_s", "tok_in", "tok_out",
   "n_tool_calls", "n_invalid"[, "error"]}
  {"seq", "agent", "kind": "tool_call", "t0", "dur_s", "tool", "args", "outcome",
   "obs_preview"[, "tests"]}
`t0` is in seconds since the recorder's first use. Outcomes: see tools.outcome."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from tools.outcome import Outcome

OBS_PREVIEW_CHARS = 500


@dataclass
class TraceTotals:
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class TraceRecorder:
    """Appends events to `path` and flushes each one, so a crash loses nothing."""

    def __init__(self, path: Path):
        self.totals = TraceTotals()
        self._seq = 0
        self._start: float | None = None
        self._lock = threading.Lock()           # agents may run tools or roles in parallel
        # lone surrogates in model output cannot be encoded; '\udc80' is a valid JSON escape
        self._file = open(path, "x", encoding="utf-8", errors="backslashreplace", newline="\n")

    def __enter__(self) -> "TraceRecorder":
        return self

    def __exit__(self, *_) -> None:
        self._file.close()

    def now(self) -> float:
        """Seconds since the first use; pass it as `t0` of an event."""
        t = time.perf_counter()
        if self._start is None:
            self._start = t
        return t - self._start

    def model_call(self, agent: str, t0: float, *, tok_in: int = 0, tok_out: int = 0,
                   n_tool_calls: int = 0, n_invalid: int = 0, error: str | None = None) -> None:
        event = {"tok_in": tok_in, "tok_out": tok_out,
                 "n_tool_calls": n_tool_calls, "n_invalid": n_invalid}
        if error is not None:
            event["error"] = error
        with self._lock:
            self.totals.model_calls += 1
            self.totals.input_tokens += tok_in
            self.totals.output_tokens += tok_out
            self._write(agent, "model_call", t0, event)

    def tool_call(self, agent: str, t0: float, *, tool: str, args: dict, outcome: Outcome,
                  obs: str, tests: dict | None = None) -> None:
        event = {"tool": tool, "args": args, "outcome": outcome,
                 "obs_preview": obs[:OBS_PREVIEW_CHARS]}
        if tests is not None:
            event["tests"] = tests
        with self._lock:
            self.totals.tool_calls += 1
            self._write(agent, "tool_call", t0, event)

    def _write(self, agent: str, kind: str, t0: float, event: dict) -> None:
        line = {"seq": self._seq, "agent": agent, "kind": kind,
                "t0": round(t0, 3), "dur_s": round(self.now() - t0, 3), **event}
        self._file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        self._file.flush()
        self._seq += 1
