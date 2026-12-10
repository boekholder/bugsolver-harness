from __future__ import annotations
import contextlib, json, time
import uuid
from pathlib import Path
from typing import Callable

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables import RunnableConfig

from agents.single_agent.single_agent import ReActAgent
from repository.repo_config import RepoConfig
from sandbox.docker_sandbox import DockerManager, Sandbox
from sandbox.repo_source import RepoSource
from sandbox.workspace import Workspace, KeepPolicy
from sandbox.test_report import OutputLimits, render
from tasks.task import BenchmarkTask
from tools.tools import build_tools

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


class Engine:

    def __init__(self, repos: dict[str, RepoConfig], project_root: Path,
                 run_root: Path, agent_factory: Callable[[], ReActAgent],
                 keep: KeepPolicy = "on_failure"):
        self.repos = repos
        self.docker = DockerManager(project_root)
        self.run_root = run_root
        self.sources = RepoSource(project_root / ".cache" / "repos")
        self.agent_factory = agent_factory
        self.keep: KeepPolicy = keep
        self.langfuse_handler: BaseCallbackHandler = CallbackHandler()
        self.run_id = uuid.uuid4()

    def run_task(self, task: BenchmarkTask) -> dict:
        repo = self.repos[task.repo_id]
        agent = self.agent_factory()
        # record task information -> metadata + run results
        record = {"task_id": task.id, "repo": repo.id, "agent": agent.describe()}

        # config langfuse for observability
        lf_config: RunnableConfig = {  # Langfuse, see below
            "callbacks": [self.langfuse_handler] if self.langfuse_handler else [],
            "run_name": task.id,
            "metadata": {"langfuse_session_id": self.run_id,
                         "langfuse_tags": [repo.id, agent.describe()["agent"], *task.metadata.tags],
                         "task_id": task.id},
        }
        task_dir = self.run_root / task.id      # holds agent/ and eval/ workspaces
        t0 = time.time()
        try:
            # Resolve repository source (local/web) and ensure base commit exists
            source = self.sources.resolve(repo, task.metadata.base_commit)

            # Workspace -> create repo workspace, init git repo, apply base commit, inject task setup
            # Sandbox -> create docker image, bind mount workspace, start docker container, run tests
            with Workspace(repo, task, task_dir / "agent", source, keep=self.keep) as ws:
                with Sandbox(self.docker, repo, task, ws.path, ws.git_dir) as sb:
                    # agent execution
                    result = agent.run(task.problem, build_tools(sb), task.budget, config=lf_config)
                # agent container is gone here: no leftover processes can touch the workspace

                # commit task trace to langfuse client
                _flush_langfuse_safely(self.langfuse_handler)

                # extract agent patches (source / test / other)
                patches = ws.get_agent_patches()

                # evaluation in a fresh workspace + container:
                # setup state + agent source patch + task test patch -> F2P + P2P
                with Workspace(repo, task, task_dir / "eval", source, keep=self.keep) as ews:
                    ews.apply_patch(patches.source, "agent_source")
                    ews.apply_task_tests()
                    with Sandbox(self.docker, repo, task, ews.path, ews.git_dir) as esb:
                        ev = esb.run_evaluation()
                    resolved = ev.exit_code == 0
                    eval_out = render(ev.exit_code, ev.output, ev.report, _EVAL_LIMITS)
                    eval_tests = {c.id: c.status for c in ev.report.cases} if ev.report else None
                    ews.failed = not resolved
                ws.failed = not resolved

            record |= {"status": result.status, "resolved": resolved, "steps": result.steps,
                       "tool_calls": result.tool_calls, "input_tokens": result.input_tokens,
                       "output_tokens": result.output_tokens, **patches.as_record(),
                       "eval_output": eval_out, "eval_tests": eval_tests, "trace": result.trace}
        except Exception as e:
            record |= {"status": "error", "resolved": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            with contextlib.suppress(OSError):
                task_dir.rmdir()            # only succeeds if no workspace was kept

        record["duration_s"] = round(time.time() - t0)
        return record

    def run_all(self, tasks: list[BenchmarkTask], out_file: Path) -> list[dict]:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        results = []
        for task in tasks:
            rec = self.run_task(task)
            results.append(rec)

            # write task results in out_file
            with open(out_file, "a", encoding="utf-8") as f:   # JSONL
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{task.id}: resolved={rec['resolved']} status={rec['status']}")
        return results