"""Smoke-Test for LLM-profiles.

Calls:
    python smoke_test.py                              # Default profile
    python smoke_test.py <profile_name>               # specific profile
    python smoke_test.py <profile_name> --ctx 12000   # with context length test
"""
from __future__ import annotations

import argparse
import sys
import time

import httpx
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from llm import get_llm, load_profile

OK, FAIL, WARN = "OK  ", "FAIL", "WARN"
failed = False


def report(status: str, name: str, detail: str = "") -> None:
    global failed
    if status == FAIL:
        failed = True
    print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))


def test_reachability(p) -> bool:
    url = f"{p.base_url}/models"
    try:
        r = httpx.get(url, headers={"Authorization": f"Bearer {p.api_key}"}, timeout=15)
    except httpx.HTTPError as e:
        report(FAIL, "Availability", f"{p.base_url}: {type(e).__name__}: {e}")
        return False

    # Server answered
    if r.status_code in (401, 403):
        report(WARN, "Availability",
               f"Server reachable, but /models responded {r.status_code} (check API-key/rights)")
        return True
    if r.status_code != 200:
        report(WARN, "Availability",
               f"Server reachable, /models not available (HTTP {r.status_code}), skip model matching")
        return True

    try:
        ids = [m.get("id") for m in r.json().get("data", [])]
    except ValueError:
        report(WARN, "Availability", "Server reachable, /models does not return JSON, skip model matching")
        return True

    report(OK, "Availability", f"Models according to server: {ids[:5]}")
    if ids and p.model not in ids:
        report(WARN, "Model name",
               f"'{p.model}' not in the list of available models")
    return True


def test_chat(llm) -> None:
    t = time.perf_counter()
    msg = llm.invoke([HumanMessage("Respond only with the word: “pong”")])
    dt = time.perf_counter() - t
    if msg.content and str(msg.content).strip():
        report(OK, "Chat", f"{dt:.1f}s, Response: {str(msg.content).strip()[:60]!r}")
    else:
        report(FAIL, "Chat", "empty response")


def test_streaming(llm) -> None:
    t0 = time.perf_counter()
    first = None
    usage = None
    chunks = 0
    for chunk in llm.stream([HumanMessage("Count from 1 to 30, separated by commas.")]):
        if first is None and chunk.content:
            first = time.perf_counter() - t0
        if chunk.content:
            chunks += 1
        if getattr(chunk, "usage_metadata", None):
            usage = chunk.usage_metadata
    total = time.perf_counter() - t0
    if chunks == 0:
        report(FAIL, "Streaming", "no chunks received")
        return
    detail = f"TTFT {first:.2f}s, in total {total:.1f}s"
    if usage and usage.get("output_tokens") and first is not None and total > first:
        tps = usage["output_tokens"] / (total - first)
        detail += f", ~{tps:.1f} Tokens/s ({usage['output_tokens']} tokens)"
    else:
        report(WARN, "Usage in stream", "Server does not provide token counts in stream")
    report(OK, "Streaming", detail)


def test_tool_calling(llm) -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Adds two integers."""
        return a + b

    msg = llm.bind_tools([add]).invoke([HumanMessage("What is 17 + 25? Use the add tool.")])
    calls = msg.tool_calls
    if not calls:
        report(FAIL, "Tool Calling", "no tool call (model lacks tool support?)")
        return
    c = calls[0]
    args = c.get("args", {})
    if c["name"] == "add" and {args.get("a"), args.get("b")} == {17, 25}:
        report(OK, "Tool Calling", f"{c['name']}({args})")
    else:
        report(WARN, "Tool Calling", f"Call present, but unexpected: {c}")


def test_context(llm, target_tokens: int) -> None:
    """Needle-in-a-Haystack: checks whether the beginning of the prompt is still being received."""
    needle = "The secret code is ZEBRA-7421."
    filler = "This is filler material for context testing. " * (target_tokens // 12)
    prompt = f"{needle}\n\n{filler}\n\nQuestion: What is the secret code? Respond only with the code."
    try:
        msg = llm.invoke([HumanMessage(prompt)], max_tokens=512)
    except Exception as e:
        report(FAIL, f"Context ~{target_tokens} tokens", f"{type(e).__name__}: {str(e)[:200]}")
        return
    used = (msg.usage_metadata or {}).get("input_tokens", "?")
    if "7421" in str(msg.content):
        report(OK, f"Context ~{target_tokens} tokens", f"Needle found (server counted {used} prompt tokens")
    else:
        report(FAIL, f"Context ~{target_tokens} tokens",
               f"Needle NOT found (server counted {used} prompt tokens). "
               "Context likely too small/truncated")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", nargs="?", default=None)
    ap.add_argument("--ctx", type=int, default=0, help="Context length test with approx. N tokens")
    args = ap.parse_args()

    p = load_profile(args.profile)
    print(f"Profile: {p.name}  (Provider: {p.provider})\n  base_url: {p.base_url}\n  model:    {p.model}\n")

    if not test_reachability(p):
        return 1
    llm = get_llm(args.profile)
    for fn in (test_chat, test_streaming, test_tool_calling):
        try:
            fn(llm)
        except Exception as e:
            report(FAIL, fn.__name__, f"{type(e).__name__}: {str(e)[:200]}")
    if args.ctx:
        test_context(llm, args.ctx)

    print("\nResult:", "ERROR" if failed else "everything OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())