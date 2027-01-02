"""Replays the reproduction steps of a task against the API, with nothing but what the steps say.

    python replay.py <task.yaml | steps.json> [out.json]

The code under test is the ``order_fulfillment`` package on the import path (PYTHONPATH=<worktree>/src).
Every step is one request through a FastAPI TestClient on a fresh, empty database. The clock starts at
2026-03-02T09:30:00Z and only moves where a step says "at <instant>:"; "through worker N:" sends the
request to the N-th of several instances that share one database file. Prints (or writes) one JSON entry
per step: the request and the answer (status, body)."""
from __future__ import annotations

import json
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient

import order_fulfillment
from order_fulfillment.api.app import build_services, create_app
from order_fulfillment.domain.common import FixedClock, SequentialIdGenerator
from order_fulfillment.persistence.database import connect, create_schema

START = datetime(2026, 3, 2, 9, 30, tzinfo=UTC)
KEYWORD = re.compile(r"^(Given|And|When) ")
REQUEST = re.compile(
    r"^(?:at (?P<at>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)(?: \([^)]*\))?: )?"
    r"(?:through worker (?P<worker>\d+): )?"
    r"`(?P<method>GET|POST|PUT|PATCH|DELETE) (?P<path>[^`]+)`"
    r"(?: `(?P<body>[^`]+)`)?"
    r"(?:, header `(?P<header>[^:`]+): (?P<value>[^`]+)`)?"
    r"(?P<rest>.*)$"
)
WORKERS = re.compile(r"^(\w+) fresh instances\b")
NUMBERS = {"two": 2, "three": 3}


class ReplayError(Exception):
    pass


def parse(step: str) -> dict[str, Any]:
    text = KEYWORD.sub("", step)
    m = REQUEST.match(text)
    if not m:
        raise ReplayError(f"not a request: {step!r}")
    rest = m["rest"].strip()
    if rest and not rest.startswith(("→", "(")):
        raise ReplayError(f"unparsed text after the request: {rest!r} in {step!r}")
    return {
        "step": step,
        "at": m["at"],
        "worker": int(m["worker"] or 1),
        "method": m["method"],
        "path": m["path"],
        "body": json.loads(m["body"]) if m["body"] else None,
        "headers": {m["header"]: m["value"]} if m["header"] else {},
        "note": rest.removeprefix("→").strip() if rest.startswith("→") else "",
        "when": step.startswith("When "),
    }


def replay(steps: list[str]) -> list[dict[str, Any]]:
    start = KEYWORD.sub("", steps[0])
    if "fresh instance" not in start or "2026-03-02T09:30:00Z" not in start:
        raise ReplayError(f"first step does not state the start: {steps[0]!r}")
    m = WORKERS.match(start)
    workers = NUMBERS[m[1]] if m else 1
    requests = [parse(s) for s in steps[1:]]
    clock = FixedClock(START)
    with tempfile.TemporaryDirectory() as tmp:
        if workers == 1:
            connections = [connect()]
        else:
            database = Path(tmp) / "shared.db"
            connections = [connect(database) for _ in range(workers)]
        create_schema(connections[0])
        clients = [
            TestClient(create_app(build_services(c, clock, SequentialIdGenerator("res"))), raise_server_exceptions=False)
            for c in connections
        ]
        out = []
        try:
            for r in requests:
                if r["at"]:
                    clock.set(datetime.fromisoformat(r["at"]))
                if r["worker"] > workers:
                    raise ReplayError(f"worker {r['worker']} does not exist: {r['step']!r}")
                response = clients[r["worker"] - 1].request(r["method"], r["path"], json=r["body"], headers=r["headers"])
                try:
                    body = response.json()
                except ValueError:
                    body = response.text
                out.append({**r, "status": response.status_code, "response": body})
        finally:
            for c in connections:
                c.close()
    return out


def main(argv: list[str]) -> int:
    source = yaml.safe_load(Path(argv[0]).read_text(encoding="utf-8"))
    steps = source["problem"]["reproduction_steps"] if isinstance(source, dict) else source
    try:
        result: Any = {"package": order_fulfillment.__file__, "steps": replay(steps)}
    except ReplayError as e:
        result = {"package": order_fulfillment.__file__, "error": str(e)}
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if len(argv) > 1:
        Path(argv[1]).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
