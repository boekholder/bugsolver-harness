from __future__ import annotations

import json
import os
from pathlib import Path

from sandbox.docker_sandbox import ExecResult
from sandbox.workspace import AgentPatches


class RunDir:
    """Everything one run (task + repetition) leaves behind; input of the offline grading.
        record.json             metadata and results, status "running" until the run has ended
        trace.jsonl             see tracing.trace
        patches/*.diff          agent changes: source, test, other
        eval/<name>*.xml|.log   JUnit reports and raw output per test run
        workspace/              kept workspaces only (see KeepPolicy)"""

    def __init__(self, path: Path):
        path.mkdir(parents=True)                # never reuse: a run must not overwrite another
        self.path = path
        self.trace_file = path / "trace.jsonl"
        self.workspace = path / "workspace"

    def write_record(self, record: dict) -> None:
        tmp = self.path / "record.json.tmp"     # replace atomically: never a half-written record
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8", errors="backslashreplace")
        os.replace(tmp, self.path / "record.json")

    def write_patches(self, patches: AgentPatches) -> None:
        d = self.path / "patches"
        d.mkdir(exist_ok=True)
        for name in ("source", "test", "other"):
            (d / f"{name}.diff").write_text(getattr(patches, name), encoding="utf-8", newline="")

    def write_test_run(self, name: str, result: ExecResult) -> None:
        write_test_run(self.path / "eval", name, result)


def write_test_run(folder: Path, name: str, result: ExecResult, log: bool = True) -> None:
    """<folder>/<name>.log (raw output, if `log`) and <name>[-i].xml (JUnit reports, if any)."""
    folder.mkdir(parents=True, exist_ok=True)
    if log:
        (folder / f"{name}.log").write_text(result.output, encoding="utf-8", newline="")
    for i, xml in enumerate(result.report_xml):
        suffix = f"-{i}" if len(result.report_xml) > 1 else ""
        (folder / f"{name}{suffix}.xml").write_bytes(xml)
