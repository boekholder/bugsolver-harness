"""Aggregation over graded runs: metrics.csv and summary per group."""
from __future__ import annotations

import csv

import pytest

import grade as grade_cli
from evaluation.aggregate import format_summary, summarize, write_csv


def run(agent="a", resolved=True, eval_status="ok", **metrics) -> dict:
    return {"run_id": "r", "task_id": "t", "repetition": 1, "agent": agent, "model": "m",
            "prompt": "strict", "profile": "p", "eval_status": eval_status,
            "a1_resolved": resolved if eval_status == "ok" else None, "a3_status": "submitted",
            "c2_violated": [], "e1_tokens_in": 100, "e1_tokens_out": 10} | metrics


def rows_of(summary, metric, subset="all", agent="a"):
    return [r for r in summary if (r["metric"], r["subset"], r["agent"]) == (metric, subset, agent)]


def one(summary, metric, subset="all", agent="a") -> dict:
    (r,) = rows_of(summary, metric, subset, agent)
    return r


def test_metrics_csv(tmp_path):
    path = tmp_path / "metrics.csv"
    write_csv([run(c2_violated=["x", "y"], b2_regressions=None), run(extra=1)], path)
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert (rows[0]["c2_violated"], rows[0]["b2_regressions"], rows[0]["a1_resolved"]) == ("x;y", "", "True")
    assert (rows[0]["extra"], rows[1]["extra"]) == ("", "1")         # union of all columns


def test_exclusion_and_counts():
    s = summarize([run(), run(resolved=False), run(eval_status="invalid"), run(eval_status=None)])
    r = one(s, "a1_resolved")
    assert (r["runs"], r["excluded_invalid"], r["excluded_error"]) == (4, 1, 1)
    assert (r["n"], r["mean"]) == (2, 0.5)
    assert one(s, "runs_included", "resolved")["n"] == 1


def test_none_is_left_out_and_booleans_are_rates():
    s = summarize([run(c1_scope_compliant=True, b2_regression_out_of_scope=None),
                   run(c1_scope_compliant=False, b2_regression_out_of_scope=0.5),
                   run(c1_scope_compliant=True, b2_regression_out_of_scope=None)])
    assert (one(s, "c1_scope_compliant")["mean"], one(s, "c1_scope_compliant")["n"]) == (0.6667, 3)
    assert (one(s, "b2_regression_out_of_scope")["mean"], one(s, "b2_regression_out_of_scope")["n"]) == (0.5, 1)
    assert not rows_of(s, "c2_violated")                            # lists are not aggregated


def test_metric_without_any_value_is_reported_empty():
    r = one(summarize([run(b2_regression_out_of_scope=None)]), "b2_regression_out_of_scope")
    assert (r["n"], r["mean"], r["ci_low"]) == (0, None, None)


def test_subsets():
    s = summarize([run(resolved=True, c3_workflow_rate=1.0), run(resolved=False, c3_workflow_rate=0.5),
                   run(resolved=False, c3_workflow_rate=0.0)])
    assert one(s, "c3_workflow_rate", "resolved")["mean"] == 1.0
    assert one(s, "c3_workflow_rate", "unresolved")["mean"] == 0.25
    assert not rows_of(s, "e1_tokens_per_resolved", "resolved")     # only for all runs


def test_categorical_metrics_become_rates():
    s = summarize([run(a3_status="submitted", c4_reproduction="valid"),
                   run(a3_status="budget_exceeded:tokens", c4_reproduction=None)])
    assert one(s, "a3_status=submitted")["mean"] == 0.5
    assert one(s, "a3_status=budget_exceeded:tokens")["mean"] == 0.5
    assert (one(s, "c4_reproduction=valid")["mean"], one(s, "c4_reproduction=valid")["n"]) == (1.0, 1)


def test_tokens_per_resolved():
    s = summarize([run(), run(resolved=False, e1_tokens_in=None, e1_tokens_out=None),
                   run(resolved=False)])
    assert one(s, "e1_tokens_per_resolved")["mean"] == 220.0
    assert one(summarize([run(resolved=False)]), "e1_tokens_per_resolved")["mean"] is None


def test_groups():
    s = summarize([run(agent="a"), run(agent="b", resolved=False), run(agent="a")])
    assert one(s, "a1_resolved", agent="a")["mean"] == 1.0
    assert one(s, "a1_resolved", agent="b")["mean"] == 0.0
    by_prompt = summarize([run(agent="a"), run(agent="b")], group_by=["prompt"])
    assert [r["n"] for r in by_prompt if r["metric"] == "a1_resolved" and r["subset"] == "all"] == [2]


def test_group_without_evaluated_runs_is_kept():
    s = summarize([run(eval_status=None)])
    assert [(r["metric"], r["n"], r["excluded_error"]) for r in s if r["subset"] == "all"] == \
           [("runs_included", 0, 1)]
    assert "1 error/aborted" in format_summary(s)


def test_bootstrap_interval_is_deterministic_and_contains_the_mean():
    rows = [run(resolved=i % 3 != 0, c3_workflow_rate=i / 10, repetition=i) for i in range(10)]
    a, b = summarize(rows), summarize(list(reversed(rows)))
    assert a == b
    r = one(a, "c3_workflow_rate")
    assert r["ci_low"] <= r["mean"] <= r["ci_high"] and r["ci_low"] < r["ci_high"]
    constant = one(a, "e1_tokens_in")
    assert constant["ci_low"] == constant["mean"] == constant["ci_high"]


def test_format_summary_shows_main_metrics_only():
    text = format_summary(summarize([run(c3_workflow_rate=0.75, d1_step=4)]))
    assert "agent=a  model=m  prompt=strict" in text
    assert "c3_workflow_rate" in text and "0.750 [0.750, 0.750]" in text
    assert "d1_step" not in text


def test_cli_needs_out_for_several_folders(tmp_path):
    with pytest.raises(SystemExit):
        grade_cli.main([str(tmp_path), str(tmp_path)])
