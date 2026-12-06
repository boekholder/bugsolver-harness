"""Smoke-Test for LLM-profiles.

Calls:
    python inference_check.py                              # Default profile
    python inference_check.py <profile_name>               # specific profile
    python inference_check.py <profile_name> --ctx 12000   # with context length test
"""
from __future__ import annotations

import argparse
import sys
import time

import httpx
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from ..inference.llm import get_llm, load_profile
from .smoke import SmokeRunner


def test_reachability(r: SmokeRunner, p) -> bool:
    url = f"{p.base_url}/models"
    try:
        resp = httpx.get(url, headers={"Authorization": f"Bearer {p.api_key}"}, timeout=15)
    except httpx.HTTPError as e:
        r.fail("Availability", f"{p.base_url}: {type(e).__name__}: {e}")
        return False

    # Server answered
    if resp.status_code in (401, 403):
        r.warn("Availability",
               f"Server reachable, but /models responded {resp.status_code} (check API-key/rights)")
        return True
    if resp.status_code != 200:
        r.warn("Availability",
               f"Server reachable, /models not available (HTTP {resp.status_code}), skip model matching")
        return True

    try:
        ids = [m.get("id") for m in resp.json().get("data", [])]
    except ValueError:
        r.warn("Availability", "Server reachable, /models does not return JSON, skip model matching")
        return True

    r.ok("Availability", f"Models according to server: {ids[:10]}")
    if ids and p.model not in ids:
        r.warn("Model name", f"'{p.model}' not in the list of available models")
    return True


def test_chat(r: SmokeRunner, llm) -> None:
    t = time.perf_counter()
    msg = llm.invoke([HumanMessage("Respond only with the word: “pong”")])
    dt = time.perf_counter() - t
    if msg.content and str(msg.content).strip():
        r.ok("Chat", f"{dt:.1f}s, Response: {str(msg.content).strip()[:60]!r}")
    else:
        r.fail("Chat", "empty response")


def test_streaming(r: SmokeRunner, llm) -> None:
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
        r.fail("Streaming", "no chunks received")
        return
    detail = f"TTFT {first:.2f}s, in total {total:.1f}s"
    if usage and usage.get("output_tokens") and first is not None and total > first:
        tps = usage["output_tokens"] / (total - first)
        detail += f", ~{tps:.1f} Tokens/s ({usage['output_tokens']} tokens)"
    else:
        r.warn("Usage in stream", "Server does not provide token counts in stream")
    r.ok("Streaming", detail)


def test_tool_calling(r: SmokeRunner, llm) -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Adds two integers."""
        return a + b

    msg = llm.bind_tools([add]).invoke([HumanMessage("What is 17 + 25? Use the add tool.")])
    calls = msg.tool_calls
    if not calls:
        r.fail("Tool Calling", "no tool call (model lacks tool support?)")
        return
    c = calls[0]
    args = c.get("args", {})
    if c["name"] == "add" and {args.get("a"), args.get("b")} == {17, 25}:
        r.ok("Tool Calling", f"{c['name']}({args})")
    else:
        r.warn("Tool Calling", f"Call present, but unexpected: {c}")


def test_context(r: SmokeRunner, llm, target_tokens: int) -> None:
    """Needle-in-a-Haystack: checks whether the beginning of the prompt is still received."""
    name = f"Context ~{target_tokens} tokens"
    needle = "The secret code is ZEBRA-7421."
    filler = "This is filler material for context testing. " * (target_tokens // 12)
    prompt = f"{needle}\n\n{filler}\n\nQuestion: What is the secret code? Respond only with the code."
    try:
        msg = llm.invoke([HumanMessage(prompt)], max_tokens=512)
    except Exception as e:
        r.fail(name, f"{type(e).__name__}: {str(e)[:200]}")
        return
    used = (msg.usage_metadata or {}).get("input_tokens", "?")
    if "7421" in str(msg.content):
        r.ok(name, f"Needle found (server counted {used} prompt tokens)")
    else:
        r.fail(name,
               f"Needle NOT found (server counted {used} prompt tokens). "
               "Context likely too small/truncated")


def run(r: SmokeRunner, profile: str | None = None, ctx: int = 0) -> None:
    p = r.run(lambda _r: load_profile(profile), name="Profile")
    if p is None:
        return
    print(f"Profile: {p.name}  (Provider: {p.provider})\n  base_url: {p.base_url}\n  model:    {p.model}\n")

    if not r.run(test_reachability, p):
        return
    llm = r.run(lambda _r: get_llm(profile), name="LLM init")
    if llm is None:
        return
    for fn in (test_chat, test_streaming, test_tool_calling):
        r.run(fn, llm)
    if ctx:
        r.run(test_context, llm, ctx, name=f"Context ~{ctx} tokens")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", nargs="?", default=None)
    ap.add_argument("--ctx", type=int, default=0, help="Context length test with approx. N tokens")
    args = ap.parse_args()

    r = SmokeRunner()
    run(r, args.profile, args.ctx)
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())