"""Aggregation over graded runs (plan section 8, step 5). Input: the dicts of graders.grade.

metrics.csv   one row per run (task + repetition), all metrics of graders.grade
summary.csv   one row per group (agent configuration), subset and metric, long format:
              <group keys>, runs, excluded_invalid, excluded_error, subset, metric, n, mean,
              ci_low, ci_high

Rules:
  - Only runs with eval_status ok are aggregated. Excluded runs are counted per group:
    `excluded_invalid` (harness or task error), `excluded_error` (not evaluated: status error,
    aborted or running).
  - Subsets: all, resolved, unresolved (by A1).
  - mean = mean over the runs where the metric is not None; n = their number. Booleans count
    as 0/1, so the mean is a rate. Categorical metrics (A3, C4) become one 0/1 metric per value,
    e.g. `a3_status=submitted`.
  - ci_low/ci_high: percentile bootstrap (95 %) over runs, with a fixed seed and the runs
    sorted by id, so the same runs give the same numbers in any input order.
  - e1_tokens_per_resolved: tokens (in + out) of all runs / resolved runs, only in subset all.
Limits: the bootstrap treats runs as independent, although repetitions of one task are not.
With few tasks the intervals are therefore too narrow."""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

GROUP_BY = ("agent", "model", "prompt")
IDS = ("run_id", "task_id", "repetition", "agent", "model", "prompt", "profile", "seed", "repo",
       "lang", "category", "root_cause_type", "overall_complexity", "eval_status", "trajectory")
CATEGORICAL = ("a3_status", "c4_reproduction")
SUBSETS = {"all": lambda m: True,
           "resolved": lambda m: m.get("a1_resolved") is True,
           "unresolved": lambda m: m.get("a1_resolved") is False}
# Main metrics of the thesis tables, shown by format_summary
MAIN = ("a1_resolved", "b1_regression_in_scope", "b2_regression_out_of_scope",
        "b3_root_cause_coverage", "c1_scope_compliant", "c3_workflow_rate", "d2_focus_rate",
        "e1_tokens_in", "e1_tokens_out", "e1_tokens_per_resolved", "e3_redundancy_rate",
        "overclaiming")
RESAMPLES, CONFIDENCE, SEED = 2000, 0.95, 0


# ---------- metrics.csv ----------
def write_csv(rows: list[dict], path: Path) -> None:
    """Columns in order of first appearance. None -> empty cell, lists -> joined with ';'."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: _cell(v) for k, v in r.items()} for r in rows)


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return ";".join(map(str, v))
    return v


# ---------- summary ----------
def summarize(rows: Iterable[dict], group_by: Iterable[str] = GROUP_BY, resamples: int = RESAMPLES,
              seed: int = SEED) -> list[dict]:
    group_by = tuple(group_by)
    groups: dict[tuple, list[dict]] = {}
    for m in sorted(rows, key=_run_key):            # same result whatever the order of the input
        groups.setdefault(tuple(m.get(k) for k in group_by), []).append(m)
    out = []
    for key, runs in sorted(groups.items(), key=lambda g: tuple(map(str, g[0]))):
        head = dict(zip(group_by, key)) | _counts(runs)
        ok = [m for m in runs if m.get("eval_status") == "ok"]
        for subset, member in SUBSETS.items():
            selected = [m for m in ok if member(m)]
            out.append(head | {"subset": subset, "metric": "runs_included", "n": len(selected),
                               "mean": None, "ci_low": None, "ci_high": None})
            for metric, stat in _metrics(selected, with_ratio=subset == "all"):
                rng = random.Random(f"{seed}|{key}|{subset}|{metric}")
                out.append(head | {"subset": subset, "metric": metric}
                           | _estimate(stat, resamples, rng))
    return out


def _run_key(m: dict) -> tuple:
    return tuple(str(m.get(k)) for k in ("run_id", "task_id")) + (m.get("repetition") or 0,)


def _counts(runs: list[dict]) -> dict:
    status = Counter(m.get("eval_status") for m in runs)
    return {"runs": len(runs), "excluded_invalid": status["invalid"], "excluded_error": status[None]}


Stat = tuple[list, Callable[[list], float | None]]


def _metrics(runs: list[dict], with_ratio: bool) -> Iterable[tuple[str, Stat]]:
    """(metric, (sample, statistic)) for every aggregable metric. The bootstrap resamples the
    sample and applies the statistic."""
    if not runs:
        return
    names = list(dict.fromkeys(k for m in runs for k in m if k not in IDS))
    for name in names:
        if name in CATEGORICAL:
            values = sorted({str(m[name]) for m in runs if m.get(name) is not None})
            for v in values:
                sample = [m[name] == v for m in runs if m.get(name) is not None]
                yield f"{name}={v}", (sample, _mean)
            continue
        sample = [m[name] for m in runs if _numeric(m.get(name))]
        if sample or all(m.get(name) is None for m in runs):     # skip lists and strings
            yield name, (sample, _mean)
    if with_ratio:
        yield "e1_tokens_per_resolved", (runs, _tokens_per_resolved)


def _numeric(v) -> bool:
    return isinstance(v, (bool, int, float))


def _mean(values: list) -> float | None:
    return sum(values) / len(values) if values else None


def _tokens_per_resolved(runs: list[dict]) -> float | None:
    """Sum of tokens over runs with a token count / resolved runs among all."""
    resolved = sum(m.get("a1_resolved") is True for m in runs)
    tokens = sum((m.get("e1_tokens_in") or 0) + (m.get("e1_tokens_out") or 0) for m in runs)
    return tokens / resolved if resolved else None


def _estimate(stat: Stat, resamples: int, rng: random.Random) -> dict:
    sample, f = stat
    value = f(sample)
    if value is None:
        return {"n": len(sample), "mean": None, "ci_low": None, "ci_high": None}
    boot = sorted(v for v in (f(rng.choices(sample, k=len(sample))) for _ in range(resamples))
                  if v is not None)
    alpha = (1 - CONFIDENCE) / 2
    return {"n": len(sample), "mean": _round(value),
            "ci_low": _round(_quantile(boot, alpha)), "ci_high": _round(_quantile(boot, 1 - alpha))}


def _quantile(values: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks (numpy's default)."""
    pos = q * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def _round(v: float) -> float:
    return round(v, 4)


# ---------- console ----------
def format_summary(summary: list[dict], group_by: Iterable[str] = GROUP_BY,
                   metrics: Iterable[str] = MAIN) -> str:
    """Main metrics of subset all, one block per group."""
    group_by, metrics = tuple(group_by), tuple(metrics)
    blocks: dict[tuple, list[str]] = {}
    for r in summary:
        key = tuple(r[k] for k in group_by)
        if key not in blocks:
            blocks[key] = ["  ".join(f"{k}={v}" for k, v in zip(group_by, key)),
                           f"  runs {r['runs']}, excluded: {r['excluded_invalid']} invalid, "
                           f"{r['excluded_error']} error/aborted"]
        if r["subset"] == "all" and r["metric"] in metrics:
            value = ("-" if r["mean"] is None
                     else f"{_fmt(r['mean'])} [{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]")
            blocks[key].append(f"  {r['metric']:<28} n={r['n']:<4} {value}")
    return "\n\n".join("\n".join(b) for b in blocks.values())


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}"
