"""Smoke-Test for Langfuse (auth check)."""
from __future__ import annotations

import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

from .smoke import SmokeRunner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)

VERIFY_TIMEOUT_S = 15  # ingestion is async, so we poll for a while
VERIFY_INTERVAL_S = 1.5


def _make_client(r: SmokeRunner):
    """Creates the Langfuse client or reports WARN if not configured/failing."""
    from langfuse import Langfuse

    public = (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip()
    secret = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip()
    host = (os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL") or "").strip()

    missing = [n for n, v in (("LANGFUSE_PUBLIC_KEY", public),
                              ("LANGFUSE_SECRET_KEY", secret),
                              ("LANGFUSE_HOST", host)) if not v]
    if missing:
        r.warn("Langfuse", f"not configured, missing: {', '.join(missing)}")
        return None, host

    try:
        return Langfuse(public_key=public, secret_key=secret, host=host), host
    except Exception as e:
        r.warn("Langfuse", f"{host}: {type(e).__name__}: {str(e)[:200]}")
        return None, host


def test_auth(r: SmokeRunner, client, host: str) -> bool:
    try:
        ok = client.auth_check()
    except Exception as e:
        r.warn("Langfuse", f"{host}: {type(e).__name__}: {str(e)[:200]}")
        return False
    if ok:
        r.ok("Langfuse", f"Auth ok ({host})")
        return True
    r.warn("Langfuse", f"Auth failed ({host}), check keys/project")
    return False


def _sdk_version() -> str:
    try:
        from importlib.metadata import version
        return version("langfuse")
    except Exception:
        return "?"


def _send_trace(client) -> str:
    """Sends one minimal trace (Langfuse Python SDK >= 5) and returns its trace id."""
    from langfuse import propagate_attributes

    trace_id = uuid.uuid4().hex  # 32 hex chars = valid OTel trace id
    with client.start_as_current_observation(
            as_type="span",
            name="smoke-check",
            trace_context={"trace_id": trace_id},
            input="ping",
    ) as span:
        with propagate_attributes(trace_name="smoke-check", tags=["smoke-check"]):
            span.update(output="pong")
    client.flush()
    return trace_id


def _fetch_trace(client, trace_id: str) -> None:
    """Raises if the trace is not (yet) readable."""
    res = client.api.observations.get_many(trace_id=trace_id, fields="core,basic,io")
    data = getattr(res, "data", res)
    if not data:
        raise LookupError("no observations ingested yet")


def _trace_url(client, trace_id: str) -> str:
    try:
        return client.get_trace_url(trace_id=trace_id)
    except Exception:
        return trace_id


def test_tracing(r: SmokeRunner, client) -> None:
    """Minimal setup test: send one trace, flush, then read it back via the API."""
    sdk = f"SDK {_sdk_version()}"
    try:
        trace_id = _send_trace(client)
    except Exception as e:
        r.fail("Tracing", f"{sdk}: sending trace failed: {type(e).__name__}: {str(e)[:200]}")
        return

    # Ingestion is asynchronous -> poll until the trace is readable
    deadline = time.monotonic() + VERIFY_TIMEOUT_S
    last_err = ""
    while True:
        try:
            _fetch_trace(client, trace_id)
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:120]}"
        if time.monotonic() >= deadline:
            r.warn("Tracing",
                   f"{sdk}: trace sent, but not readable after {VERIFY_TIMEOUT_S}s "
                   f"(ingestion lag, worker down or key lacks read rights?) last: {last_err}")
            return
        time.sleep(VERIFY_INTERVAL_S)

    r.ok("Tracing", f"{sdk}: trace sent and read back ({_trace_url(client, trace_id)})")


def run(r: SmokeRunner) -> None:
    client, host = _make_client(r)
    if client is None:
        return
    try:
        if r.run(test_auth, client, host, name="Langfuse"):
            r.run(test_tracing, client, name="Tracing")
    finally:
        client.shutdown()


def main() -> int:
    r = SmokeRunner()
    run(r)
    return r.finish()


if __name__ == "__main__":
    sys.exit(main())