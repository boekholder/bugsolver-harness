"""Grades finished runs and aggregates them per agent (see evaluation.aggregate).
    python src/grade.py runs/<run_id> [runs/<run_id> ...] [--out DIR] [--group-by agent,model,prompt]
Writes DIR/metrics.csv (one row per run) and DIR/summary.csv (per group), prints the main
metrics. DIR defaults to the run folder if there is exactly one."""
import argparse
import sys
from pathlib import Path

from evaluation.aggregate import GROUP_BY, format_summary, summarize, write_csv
from evaluation.bundle import find_runs, load_bundle
from evaluation.graders import grade
from repository.repo_config import load_repos
from tasks.task import load_tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade finished runs (offline) and aggregate them")
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/<run_id>")
    parser.add_argument("--out", type=Path, help="output folder (default: the run folder if only one)")
    parser.add_argument("--group-by", default=",".join(GROUP_BY),
                        help=f"columns of metrics.csv to group by (default: {','.join(GROUP_BY)})")
    args = parser.parse_args(argv)
    if args.out is None and len(args.runs) > 1:
        parser.error("--out is required for more than one run folder")
    out = args.out or args.runs[0]
    group_by = [c.strip() for c in args.group_by.split(",") if c.strip()]

    root = Path(__file__).resolve().parents[1]
    repos = load_repos(root / "config/repositories.yaml")
    tasks = {t.id: t for t in load_tasks(repos, root)}
    rows, failed = [], []
    for run in args.runs:
        found = find_runs(run)
        if not found:
            parser.error(f"no runs in {run}")
        for path in found:
            try:
                rows.append(grade(load_bundle(path, tasks, repos)))
            except (ValueError, OSError) as e:      # JSONDecodeError is a ValueError
                failed.append(path)
                print(f"skipped {path}: {type(e).__name__}: {e}", file=sys.stderr)
    if not rows:
        parser.error("no run could be graded")

    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out / "metrics.csv")
    summary = summarize(rows, group_by)
    write_csv(summary, out / "summary.csv")
    print(format_summary(summary, group_by))
    print(f"\n{len(rows)} runs graded, {len(failed)} skipped -> {out / 'metrics.csv'}, "
          f"{out / 'summary.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
