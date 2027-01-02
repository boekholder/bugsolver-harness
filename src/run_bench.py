import argparse
import sys
from pathlib import Path

from agents.single_agent.single_agent import ReActAgent
from repository.repo_config import RepoConfig, load_repos
from runner.engine import Engine
from tasks.task import BenchmarkTask, load_tasks
from tasks.validation import baseline_status

import faulthandler; faulthandler.dump_traceback_later(120, repeat=True)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="bugsolver-harness: Agent based automated bug fixing")
    parser.add_argument("--repos", nargs="+", help="repository ids for benchmarks", required=False)
    parser.add_argument("--profile", default=None,  help="inference provider profile", required=False)
    parser.add_argument("--repetitions", type=int, default=1, help="runs per task, each with its own seed")
    parser.add_argument("--seed", type=int, default=None,
                        help="base seed instead of the profile's; repetition r uses seed + r - 1. "
                             "Give every bench call its own range, or runs repeat exactly")
    args = parser.parse_args(argv)
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    return args

def warn_unvalidated(tasks: list[BenchmarkTask], repos: dict[str, RepoConfig]) -> None:
    """Runs on unvalidated tasks work, but A2/B1 stay empty and a faulty task wastes the run."""
    problems = [(t.id, status) for t in tasks
                if (status := baseline_status(t, repos[t.repo_id])[0]) != "ok"]
    if not problems:
        return
    print("WARNING: tasks without a current, valid baseline (A2/B1 will not be graded):", file=sys.stderr)
    for task_id, status in problems:
        print(f"  {task_id}: {status}", file=sys.stderr)
    print("  -> python src/validate_tasks.py", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    selected_repos = args.repos
    selected_profile = args.profile


    root = Path(__file__).resolve().parents[1]
    repos = load_repos(root / "config/repositories.yaml", selected_repos)
    tasks = load_tasks(repos, root)
    warn_unvalidated(tasks, repos)
    engine = Engine(
        repos=repos,
        project_root=root,
        run_root=root / "runs",
        run_name="single",
        agent_factory=lambda repetition: ReActAgent(selected_profile, seed_offset=repetition - 1,
                                                    seed=args.seed))

    engine.run_all(tasks, args.repetitions)
    print(f"Results: {engine.run_path}")


    return 0

if __name__ == "__main__":
    sys.exit(main())
