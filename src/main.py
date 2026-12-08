import argparse
import sys
from pathlib import Path

from agents.single_agent.single_agent import ReActAgent
from repository.repo_config import load_repos
from runner.engine import Engine
from tasks.task import load_tasks

import faulthandler; faulthandler.dump_traceback_later(120, repeat=True)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="bugsolver-harness: Agent based automated bug fixing")
    parser.add_argument("--repos", nargs="+", help="repository ids for benchmarks", required=False)
    parser.add_argument("--profile", default=None,  help="inference provider profile", required=False)
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected_repos = args.repos
    selected_profile = args.profile


    root = Path(__file__).resolve().parents[1]
    repos = load_repos(root / "config/repositories.yaml", selected_repos)
    tasks = load_tasks(repos, root)
    engine = Engine(
        repos=repos,
        project_root=root,
        run_root=root / "runs/react-v1",
        agent_factory=lambda: ReActAgent(selected_profile))

    engine.run_all(tasks, root / "runs/react-v1/results.jsonl")


    return 0

if __name__ == "__main__":
    sys.exit(main())
