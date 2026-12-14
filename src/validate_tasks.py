"""Validates benchmark tasks and writes the JUnit ids of their F2P/P2P tests into task.yaml.
    python src/validate_tasks.py [--tasks ID ...] [--repos ID ...] [--force]
Per task: whole suite before and after the gold patch, plausibility checks (F2P red before the
gold patch, green after it; P2P green in both). Results are cached in <task_dir>/baseline/,
see runner.validation. Exit code 1 if a task is invalid."""
import argparse
import sys
from pathlib import Path

from repository.repo_config import load_repos
from runner.validation import TaskValidator
from tasks.task import load_tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate benchmark tasks (needs Docker)")
    parser.add_argument("--repos", nargs="+", help="repository ids")
    parser.add_argument("--tasks", nargs="+", help="task ids (default: all)")
    parser.add_argument("--force", action="store_true", help="ignore cached baselines")
    parser.add_argument("--keep", choices=("never", "on_failure", "always"), default="never",
                        help="keep the validation workspaces in .cache/validation/")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    repos = load_repos(root / "config/repositories.yaml", args.repos)
    tasks = load_tasks(repos, root, set(args.tasks) if args.tasks else None)
    if args.tasks and (unknown := set(args.tasks) - {t.id for t in tasks}):
        parser.error(f"unknown tasks: {', '.join(sorted(unknown))}")

    validator = TaskValidator(repos, root, keep=args.keep)
    failed = 0
    for task in tasks:
        result = None if args.force else validator.cached(task)
        source = "cached"
        if result is None:
            source = "validated"
            try:
                result = validator.validate(task)
            except Exception as e:          # harness error: report and go on with the next task
                result = {"ok": False, "errors": [f"{type(e).__name__}: {e}"], "warnings": []}
        failed += not result["ok"]
        print(f"{task.id}: {'ok' if result['ok'] else 'INVALID'} ({source}"
              + (f", {len(result['fail_to_pass_ids'])} F2P, {len(result['pass_to_pass_ids'])} P2P"
                 if result["ok"] else "") + ")")
        for msg in result["errors"]:
            print(f"  error:   {msg}")
        for msg in result["warnings"]:
            print(f"  warning: {msg}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
