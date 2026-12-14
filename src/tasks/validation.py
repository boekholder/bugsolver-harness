"""Task validation, pure part: checks the baseline test runs of a task, derives the JUnit ids
of its F2P and P2P tests and reads the stored baseline. No Docker; the runs come from
runner.validation.

Baseline runs (docs/evaluation-plan.md, section 4):
  base-bug    whole suite on setup + test patch
  base-gold   whole suite on setup + gold + test patch
  select-f2p  the task's F2P entries on the gold state  -> their JUnit ids
  select-p2p  the task's P2P entries on the gold state  -> their JUnit ids

The ids come from running the task's own entries through the runner, not from translating
them: how a runner names test cases (e.g. pytest `tests/x.py::t` -> JUnit `tests.x::t[p]`)
stays the runner's business.

Stored in <task_dir>/baseline/ (generated, task.yaml stays hand-written):
  validation.json         result, JUnit ids, fingerprint of the inputs
  base-bug.xml            JUnit reports of the whole suite, the gold one is the reference for
  base-gold.xml           out-of-scope regressions (B2)
  <run>.log, select-*.xml only if the task is invalid, to find the cause"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from repository.repo_config import RepoConfig
from tasks.task import BenchmarkTask

if TYPE_CHECKING:
    from sandbox.docker_sandbox import ExecResult

BASELINE_DIR = "baseline"
RESULT_FILE = "validation.json"
RUNS = ("base-bug", "base-gold", "select-f2p", "select-p2p")


@dataclass
class Validation:
    f2p_ids: list[str] = field(default_factory=list)
    p2p_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, dict[str, int]] = field(default_factory=dict)    # run -> status -> n

    @property
    def ok(self) -> bool:
        return not self.errors


def _statuses(ev: ExecResult) -> dict[str, str]:
    return {c.id: c.status for c in ev.report.cases}


def _short(ids) -> str:
    ids = sorted(ids)
    more = f" (+{len(ids) - 5} more)" if len(ids) > 5 else ""
    return ", ".join(ids[:5]) + more


def check(runs: dict[str, ExecResult], n_f2p: int, n_p2p: int) -> Validation:
    """`runs`: results by name (RUNS); a select run is missing if the task lists no such tests.
    `n_f2p`, `n_p2p`: number of F2P/P2P entries in task.yaml."""
    v = Validation()
    for name, ev in runs.items():
        if ev.report is None:
            v.errors.append(f"{name}: the runner has no report config; ids cannot be determined")
        elif not ev.report:
            v.errors.append(f"{name}: no test ran (exit code {ev.exit_code})")
        else:
            v.counts[name] = dict(ev.report.counts)
    if v.errors:
        return v

    bug, gold = _statuses(runs["base-bug"]), _statuses(runs["base-gold"])
    f2p, p2p = (list(_statuses(runs[n])) if n in runs else [] for n in ("select-f2p", "select-p2p"))
    v.f2p_ids, v.p2p_ids = f2p, p2p

    # selection: every entry must select something, and nothing twice
    if n_f2p == 0:
        v.errors.append("task lists no fail_to_pass_tests")
    for name, ids, n in (("select-f2p", f2p, n_f2p), ("select-p2p", p2p, n_p2p)):
        if len(ids) < n:
            v.errors.append(f"{name}: {n} entries in task.yaml, but only {len(ids)} test cases ran")
    if overlap := set(f2p) & set(p2p):
        v.errors.append(f"tests are both F2P and P2P: {_short(overlap)}")
    if missing := (set(f2p) | set(p2p)) - gold.keys():
        v.errors.append(f"selected tests missing from the base-gold suite run: {_short(missing)}")

    # plausibility: F2P red before the gold patch, green after it; P2P green in both
    _expect(v, "F2P", f2p, bug, "base-bug", {"failed", "error"})
    _expect(v, "F2P", f2p, gold, "base-gold", {"passed"})
    _expect(v, "P2P", p2p, bug, "base-bug", {"passed"})
    _expect(v, "P2P", p2p, gold, "base-gold", {"passed"})

    # hints on the rest of the suite: not wrong, but worth a look
    listed = set(f2p) | set(p2p)
    if broken := {i for i, s in gold.items() if s in ("failed", "error") and i not in listed}:
        v.warnings.append(f"{len(broken)} tests fail in base-gold and count for no regression: "
                          f"{_short(broken)}")
    if fixed := {i for i, s in gold.items()
                 if s == "passed" and bug.get(i) in ("failed", "error") and i not in listed}:
        v.warnings.append(f"{len(fixed)} tests are fixed by the gold patch but not listed as F2P: "
                          f"{_short(fixed)}")
    return v


def _expect(v: Validation, kind: str, ids: list[str], statuses: dict[str, str], run: str,
            allowed: set[str]) -> None:
    wrong = {f"{i} ({statuses.get(i, 'missing')})" for i in ids if statuses.get(i) not in allowed}
    if wrong:
        v.errors.append(f"{kind} expected {'/'.join(sorted(allowed))} in {run}: {_short(wrong)}")


# ---------- stored baseline ----------
def fingerprint(task: BenchmarkTask, repo: RepoConfig) -> dict:
    """Everything the baseline depends on. A change in any of it makes the baseline stale.
    Not covered: the content of the Docker image (rebuilt image with the same name)."""
    ev = task.evaluation
    runner = next((r for r in repo.test_runners if r.name == ev.test_runner), None)
    return {"base_commit": task.metadata.base_commit,
            "patches": {k: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                        for k, p in task.patches.model_dump().items()},
            "fail_to_pass_tests": list(ev.fail_to_pass_tests),
            "pass_to_pass_tests": list(ev.pass_to_pass_tests),
            "runner": json.loads(json.dumps(dataclasses.asdict(runner), default=str)) if runner else None,
            "image": repo.docker.image}


def baseline_dir(task: BenchmarkTask) -> Path:
    return Path(task.task_dir) / BASELINE_DIR


def baseline_status(task: BenchmarkTask, repo: RepoConfig) -> tuple[str, dict | None]:
    """(status, content of validation.json). Status:
    ok       validated, valid and current
    missing  never validated
    stale    inputs changed since the validation (see fingerprint)
    invalid  current, but the task failed the validation"""
    file = baseline_dir(task) / RESULT_FILE
    if not file.is_file():
        return "missing", None
    stored = json.loads(file.read_text(encoding="utf-8"))
    if stored.get("inputs") != fingerprint(task, repo):
        return "stale", stored
    return ("ok" if stored.get("ok") else "invalid"), stored


def load_baseline(task: BenchmarkTask, repo: RepoConfig) -> dict | None:
    """Content of validation.json if the task is valid and the baseline is current, else None."""
    status, stored = baseline_status(task, repo)
    return stored if status == "ok" else None
