"""Runner-agnostic test results: JUnit XML parsing and compact rendering for agents.

JUnit XML is the de-facto exchange format of CI systems and is written by test runners of
most ecosystems (natively or via a reporter plugin configured in the repo's Docker image).
Only generic JUnit structure is interpreted here, never runner-specific output."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

# Parsed on the host, but written by code the agent controls: bound the input size.
# (ElementTree resolves no external entities; the bundled expat guards against entity bombs.)
MAX_REPORT_BYTES = 20_000_000

Status = Literal["passed", "failed", "error", "skipped"]
_PROBLEMS: tuple[Status, ...] = ("failed", "error")


@dataclass(frozen=True)
class TestCase:
    __test__ = False                # not a pytest test class
    classname: str
    name: str
    status: Status
    file: str = ""
    message: str = ""
    details: str = ""
    time: float = 0.0

    @property
    def id(self) -> str:
        return f"{self.classname}::{self.name}" if self.classname else self.name


@dataclass
class TestReport:
    __test__ = False
    cases: list[TestCase] = field(default_factory=list)

    @property
    def counts(self) -> Counter:
        return Counter(c.status for c in self.cases)

    @property
    def problems(self) -> list[TestCase]:
        return [c for c in self.cases if c.status in _PROBLEMS]

    def __bool__(self) -> bool:
        return bool(self.cases)


def _case(el: ET.Element) -> TestCase:
    # Surefire reruns: <flakyFailure>/<rerunFailure> accompany the final outcome; the
    # final <failure>/<error> (or its absence) decides.
    status: Status = "passed"
    detail_el = None
    for tag, st in (("error", "error"), ("failure", "failed"), ("skipped", "skipped")):
        child = el.find(tag)
        if child is not None:
            status, detail_el = st, child
            break
    message = details = ""
    if detail_el is not None:
        details = (detail_el.text or "").strip()
        message = (detail_el.get("message") or "").strip()
        if not message and details:
            message = details.splitlines()[0]
    try:
        time = float(el.get("time") or 0)
    except ValueError:
        time = 0.0
    return TestCase(classname=el.get("classname") or "", name=el.get("name") or "",
                    status=status, file=el.get("file") or "", message=message,
                    details=details, time=time)


def parse_junit(documents: Iterable[bytes | str]) -> TestReport:
    """Merges any number of JUnit XML documents (root <testsuites> or <testsuite>,
    nested suites). Unparsable documents are skipped: the caller falls back to raw output."""
    report = TestReport()
    for doc in documents:
        if len(doc) > MAX_REPORT_BYTES:
            continue
        try:
            root = ET.fromstring(doc)
        except ET.ParseError:
            continue
        report.cases.extend(_case(el) for el in root.iter("testcase"))
    return report


def load_junit_files(folder: Path, name: str) -> TestReport | None:
    """Report of a stored test run: <folder>/<name>.xml or <name>-<i>.xml (as written by
    runner.run_dir.write_test_run). None if there is no such file."""
    files = [folder / f"{name}.xml", *sorted(folder.glob(f"{name}-[0-9]*.xml"))]
    docs = [f.read_bytes() for f in files if f.is_file()]
    return parse_junit(docs) if docs else None


# ---------- rendering ----------
@dataclass(frozen=True)
class OutputLimits:
    """Size of a test observation; kept small for local models with short contexts."""
    max_problems: int = 5           # failed/error tests shown in detail
    max_detail_lines: int = 15      # tail of each failure text (assertion is usually last)
    max_line_chars: int = 300
    raw_head_chars: int = 1500      # fallback without report: start of raw output (build errors)...
    raw_tail_chars: int = 2500      # ...and its end (summary, timeout marker)


def clip_middle(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}"


def _short(line: str, n: int) -> str:
    return line if len(line) <= n else line[:n] + "..."


def summary_line(exit_code: int, report: TestReport) -> str:
    c = report.counts
    return (f"exit_code={exit_code} | {c['passed']} passed, {c['failed']} failed, "
            f"{c['error']} errors, {c['skipped']} skipped")


def render(exit_code: int, raw: str, report: TestReport | None,
           limits: OutputLimits = OutputLimits()) -> str:
    """Compact observation: counts + details of failing tests. Without a usable report
    (build/collection error, crash, timeout, runner without report config) the raw output
    is shown with head and tail."""
    if not report:
        note = "" if report is None else " (no test report produced)"
        return (f"exit_code={exit_code}{note}\n"
                + clip_middle(raw, limits.raw_head_chars, limits.raw_tail_chars))

    lines = [summary_line(exit_code, report)]
    problems = report.problems
    for case in problems[:limits.max_problems]:
        label = "ERROR" if case.status == "error" else "FAILED"
        lines.append(f"{label} {case.id}")
        if case.message:
            lines.append("  " + _short(case.message.splitlines()[0], limits.max_line_chars))
        detail = case.details.splitlines()[-limits.max_detail_lines:]
        lines.extend("  | " + _short(l, limits.max_line_chars) for l in detail if l.strip())
    if len(problems) > limits.max_problems:
        lines.append(f"(+{len(problems) - limits.max_problems} more failing tests not shown)")

    if exit_code != 0 and not problems:
        # runner failed outside of any test case (suite-level error, timeout, crash)
        lines.append("No failing test in report, but non-zero exit code. Raw output:")
        lines.append(clip_middle(raw, limits.raw_head_chars // 2, limits.raw_tail_chars // 2))
    return "\n".join(lines)
