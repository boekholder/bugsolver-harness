"""Grades finished runs: one JSON object per run on stdout.
    python src/grade.py runs/<run_id> [...]"""
import argparse
import json
import sys
from pathlib import Path

from evaluation.bundle import find_runs, load_bundle
from evaluation.graders import grade
from repository.repo_config import load_repos
from tasks.task import load_tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade finished runs (offline)")
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/<run_id>")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    repos = load_repos(root / "config/repositories.yaml")
    tasks = {t.id: t for t in load_tasks(repos, root)}
    for run in args.runs:
        found = find_runs(run)
        if not found:
            parser.error(f"no runs in {run}")
        for path in found:
            print(json.dumps(grade(load_bundle(path, tasks, repos))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
