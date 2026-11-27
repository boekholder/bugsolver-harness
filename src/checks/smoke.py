"""Central runner for smoke checks.

Usage in a check module:

    from smoke import SmokeRunner

    def test_something(r: SmokeRunner, thing) -> None:
        r.ok("Something", "works")          # or r.warn(...) / r.fail(...)

    def run(r: SmokeRunner) -> None:        # reusable by run_all.py
        r.run(test_something, thing)

    def main() -> int:
        r = SmokeRunner()
        run(r)
        return r.finish()

Conventions:
  * a check is any callable ``fn(r, *args, **kwargs)``
  * uncaught exceptions inside a check are reported as FAIL (the run continues)
  * only FAIL makes the exit code non-zero; WARN does not
"""
from __future__ import annotations

import time
from collections import Counter
from enum import Enum
from typing import Any, Callable


class Status(str, Enum):
    OK = "OK  "
    WARN = "WARN"
    FAIL = "FAIL"


class SmokeRunner:
    def __init__(self, title: str | None = None, verbose_timing: bool = False) -> None:
        self.results: list[tuple[Status, str, str]] = []
        self.verbose_timing = verbose_timing
        if title:
            print(title)

    # --- reporting -------------------------------------------------------
    def report(self, status: Status, name: str, detail: str = "") -> None:
        self.results.append((status, name, detail))
        print(f"[{status.value}] {name}" + (f"  {detail}" if detail else ""))

    def ok(self, name: str, detail: str = "") -> None:
        self.report(Status.OK, name, detail)

    def warn(self, name: str, detail: str = "") -> None:
        self.report(Status.WARN, name, detail)

    def fail(self, name: str, detail: str = "") -> None:
        self.report(Status.FAIL, name, detail)

    # --- execution -------------------------------------------------------
    def run(self, fn: Callable[..., Any], *args: Any, name: str | None = None, **kwargs: Any) -> Any:
        """Run a check. Exceptions become FAIL; returns the check's return value
        (or None if it raised)."""
        label = name or fn.__name__
        t0 = time.perf_counter()
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:
            self.fail(label, f"{type(e).__name__}: {str(e)[:200]}")
            return None
        finally:
            if self.verbose_timing:
                print(f"       ({label}: {time.perf_counter() - t0:.2f}s)")

    # --- result ----------------------------------------------------------
    @property
    def failed(self) -> bool:
        return any(s is Status.FAIL for s, _, _ in self.results)

    def finish(self, ok_message: str = "everything OK") -> int:
        counts = Counter(s for s, _, _ in self.results)
        summary = ", ".join(f"{counts[s]} {s.name}" for s in Status if counts[s])
        print("\nResult:", "ERROR" if self.failed else ok_message, f"({summary})" if summary else "")
        return 1 if self.failed else 0