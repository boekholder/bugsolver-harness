from __future__ import annotations
import contextlib, json, time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig

from agents.single_agent.single_agent import ReActAgent
from repository.repo_config import RepoConfig
from runner.run_dir import RunDir
from sandbox.docker_sandbox import DockerManager, ExecResult, Sandbox
from sandbox.repo_source import RepoSource
from sandbox.workspace import AgentPatches, Workspace, KeepPolicy
from sandbox.test_report import OutputLimits, render
from tasks.task import BenchmarkTask
from tools.tools import build_tools
from tracing.trace import TraceRecorder

from langfuse.langchain import CallbackHandler
from langfuse import get_client

# TODO: temporary:  move to something like langfuse_handler
def _flush_langfuse_safely(handler) -> None:
    if not handler:
        return
    try:
        client = getattr(handler, "client", None) or get_client()
        client.flush()
    except Exception as flush_err:
        print(f"Langfuse flush failed: {flush_err}")

# eval output is for the run record, not for a model context: show more
_EVAL_LIMITS = OutputLimits(max_problems=20, max_detail_lines=30)


def _incomplete(ev: ExecResult, n_expected: int) -> bool:
    """True if a test run did not execute all expected tests. `n_expected`: number of test ids
    asked for; a parametrized test yields several cases, so more cases are fine."""
    if ev.report is None:               # runner without report config: only the exit code is known
        return ev.exit_code != 0
    if len(ev.report.cases) < n_expected:
        return True
    return ev.exit_code != 0 and not ev.report.problems     # failed outside of any test


class Engine:
    """Results go to <run_root>/<run_id>/<task>/<repetition>/ (see RunDir), plus all records
    in <run_root>/<run_id>/results.jsonl."""

    def __init__(self, repos: dict[str, RepoConfig], project_root: Path,
                 run_root: Path, agent_factory: Callable[[int], ReActAgent],
                 keep: KeepPolicy = "on_failure", run_name: str = "run"):
        """`agent_factory` gets the repetition (1-based), e.g. to vary the seed."""
        self.repos = repos
        self.docker = DockerManager(project_root)
        self.run_id = f"{run_name}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.run_path = run_root / self.run_id
        self.sources = RepoSource(project_root / ".cache" / "repos")
        self.agent_factory = agent_factory
        self.keep: KeepPolicy = keep
        self.langfuse_handler: BaseCallbackHandler = CallbackHandler()
        self._gold_ok: dict[str, bool] = {}     # task id -> evaluation works with the gold patch

    def run_task(self, task: BenchmarkTask, repetition: int = 1) -> dict:
        """Runs and evaluates one task. Fields of the record:
        status:      how the agent ended (AgentResult.status), or error | aborted
        eval_status: ok | invalid (harness or task error) | None (not evaluated)
        resolved:    True | False, None unless eval_status is ok"""
        repo = self.repos[task.repo_id]
        agent = self.agent_factory(repetition)
        run = RunDir(self.run_path / task.id / f"{repetition:02d}")
        # record task information -> metadata + run results
        record = {"run_id": self.run_id, "task_id": task.id, "repetition": repetition,
                  "repo": repo.id, "agent": agent.describe(),
                  "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "status": "running", "eval_status": None, "resolved": None}
        run.write_record(record)
        t0 = time.time()
        with TraceRecorder(run.trace_file) as trace:
            try:
                self._execute(task, repo, agent, trace, run, record)
            except Exception as e:
                record |= {"status": "error", "error": f"{type(e).__name__}: {e}"}
            except BaseException as e:          # e.g. Ctrl+C
                record |= {"status": "aborted", "error": type(e).__name__}
                raise
            finally:
                with contextlib.suppress(OSError):
                    run.workspace.rmdir()       # only succeeds if no workspace was kept
                totals = trace.totals
                record |= {"steps": totals.model_calls, "tool_calls": totals.tool_calls,
                           "input_tokens": totals.input_tokens, "output_tokens": totals.output_tokens,
                           "duration_s": round(time.time() - t0)}
                run.write_record(record)
        return record

    def _execute(self, task: BenchmarkTask, repo: RepoConfig, agent: ReActAgent,
                 trace: TraceRecorder, run: RunDir, record: dict) -> None:
        """Agent run + evaluation; updates `record` as results become available."""
        # config langfuse for observability
        lf_config: RunnableConfig = {  # Langfuse, see below
            "callbacks": [self.langfuse_handler] if self.langfuse_handler else [],
            "run_name": task.id,
            "metadata": {"langfuse_session_id": self.run_id,
                         "langfuse_tags": [repo.id, agent.describe()["agent"], *task.metadata.tags],
                         "task_id": task.id, "repetition": record["repetition"]},
        }
        # Resolve repository source (local/web) and ensure base commit exists
        source = self.sources.resolve(repo, task.metadata.base_commit)

        # Workspace -> create repo workspace, init git repo, apply base commit, inject task setup
        # Sandbox -> create docker image, bind mount workspace, start docker container, run tests
        with Workspace(repo, task, run.workspace / "agent", source, keep=self.keep) as ws:
            try:
                with Sandbox(self.docker, repo, task, ws.path, ws.git_dir) as sb:
                    # agent execution
                    result = agent.run(task.problem, build_tools(sb), task.budget, trace,
                                       config=lf_config)
            except BaseException:
                with contextlib.suppress(Exception):
                    run.write_patches(ws.get_agent_patches())       # what the agent did so far
                raise
            finally:
                # commit task trace to langfuse client
                _flush_langfuse_safely(self.langfuse_handler)
            # agent container is gone here: no leftover processes can touch the workspace
            record |= {"status": result.status, "summary": result.summary}

            # extract agent patches (source / test / other)
            patches = ws.get_agent_patches()
            run.write_patches(patches)

            try:
                record |= self._evaluate(task, repo, source, patches, run)
            except Exception as e:              # harness error: says nothing about the agent
                record |= {"eval_status": "invalid", "eval_error": f"{type(e).__name__}: {e}"}
            ws.failed = not record["resolved"]

    # ---------- Evaluation ----------
    def _evaluate(self, task: BenchmarkTask, repo: RepoConfig, source: Path,
                  patches: AgentPatches, run: RunDir) -> dict:
        ev = self._run_eval(task, repo, source, run, "eval-target",
                            lambda ws: ws.apply_patch(patches.source, "agent_source"))
        incomplete = _incomplete(ev, self._n_eval_tests(task))
        result = {"eval_output": render(ev.exit_code, ev.output, ev.report, _EVAL_LIMITS),
                  "eval_tests": {c.id: c.status for c in ev.report.cases} if ev.report else None}
        # Missing tests: either the agent broke the code (e.g. syntax error) or the harness/task
        # is faulty (e.g. wrong test ids). The gold patch tells them apart.
        if incomplete and not self._gold_passes(task, repo, source, run):
            return result | {"eval_status": "invalid",
                             "eval_error": "expected tests did not run and the gold patch fails as well"}
        return result | {"eval_status": "ok", "resolved": ev.exit_code == 0 and not incomplete}

    def _gold_passes(self, task: BenchmarkTask, repo: RepoConfig, source: Path, run: RunDir) -> bool:
        if task.id not in self._gold_ok:
            ev = self._run_eval(task, repo, source, run, "gold-control", lambda ws: ws.apply_gold())
            self._gold_ok[task.id] = (ev.exit_code == 0
                                      and not _incomplete(ev, self._n_eval_tests(task)))
        return self._gold_ok[task.id]

    @staticmethod
    def _n_eval_tests(task: BenchmarkTask) -> int:
        return len({*task.evaluation.fail_to_pass_tests, *task.evaluation.pass_to_pass_tests})

    def _run_eval(self, task: BenchmarkTask, repo: RepoConfig, source: Path, run: RunDir,
                  name: str, apply_fix: Callable[[Workspace], None]) -> ExecResult:
        """Evaluation in a fresh workspace + container:
        setup state + fix + task test patch -> F2P + P2P"""
        with Workspace(repo, task, run.workspace / name, source, keep=self.keep) as ws:
            apply_fix(ws)
            ws.apply_task_tests()
            with Sandbox(self.docker, repo, task, ws.path, ws.git_dir) as sb:
                ev = sb.run_evaluation()
            run.write_test_run(name, ev)
            ws.failed = ev.exit_code != 0
        return ev

    def run_all(self, tasks: list[BenchmarkTask], repetitions: int = 1) -> list[dict]:
        out_file = self.run_path / "results.jsonl"
        results = []
        for repetition in range(1, repetitions + 1):    # outer loop: an aborted run stays balanced
            for task in tasks:
                rec = self.run_task(task, repetition)
                results.append(rec)

                # write task results in out_file
                with open(out_file, "a", encoding="utf-8", errors="backslashreplace") as f:   # JSONL
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{task.id} #{repetition}: resolved={rec['resolved']} status={rec['status']} "
                      f"eval={rec['eval_status']}")
        return results
