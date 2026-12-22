"""Graders on synthetic runs. One task: bug in src/app.x, lines 20-21; tests in tests/."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

import grade as grade_cli
from evaluation.bundle import EvalBundle, find_runs, load_bundle
from evaluation.graders import (grade, grade_accuracy, grade_behavior, grade_constraints,
                                grade_localization, grade_reproduction, grade_resources,
                                grade_scope, grade_smells,
                                grade_success, grade_trajectory, grade_workflow)
from evaluation.trace_view import KIND_CODES, TOOL_KINDS
from repository.repo_config import DockerConfig, RepoConfig, load_repos
from tasks.task import BenchmarkTask

REPO = RepoConfig(id="demo", url="", default_branch="main", docker=DockerConfig("D", ".", "i"),
                  test_runners=(), source_paths=("src",), test_paths=("tests",),
                  editable_paths=("src", "tests"), dependency_files=("deps.lock",))
SRC, TEST = "src/app.x", "tests/app_test.x"


def make_task(**constraints) -> BenchmarkTask:
    loc = {"file": SRC, "symbol": "f", "from_line": 20, "to_line": 21}
    level = dict.fromkeys(("dependency_complexity", "diagnosis_complexity", "repair_complexity",
                           "locality", "test_complexity", "overall_complexity"), "low")
    return BenchmarkTask(
        id="t", repo_id="demo", task_dir=".",
        metadata=dict(lang="x", lang_version="1", base_commit="c", title="t", category="c",
                      difficulty_dimensions=level),
        problem=dict(error_desc="e", actual_behavior="a", expected_behavior="b"),
        ground_truth=dict(description="d", root_cause=dict(type="t", description="d"),
                          locations=[loc, loc | {"from_line": 100, "to_line": 100}],
                          related_components=["src/lib"], expected_files=[SRC, TEST]),
        patches=dict(setup_patch="s", test_patch="t", gold_patch="g"),
        budget=dict(max_steps=1, max_tokens=1, timeout_s=1, max_model_calls=1, max_tool_calls=1,
                    max_content_tokens=1, max_retries=0),
        evaluation=dict(fail_to_pass_tests=[], test_runner="u"),
        constraints=dict(edit_scope=[SRC, TEST], max_changed_src_files=1,
                         max_changed_src_lines=3) | constraints)


def bundle(*calls, record=None, patches=None, **constraints) -> EvalBundle:
    """One model call per tool call, or per list of tool calls (issued together).
    `patches`: changes by area, missing areas are empty."""
    events = []
    for step in calls:
        step = step if isinstance(step, list) else [step]
        t = float(len(events))
        events.append({"seq": len(events), "agent": "main", "kind": "model_call", "t0": t,
                       "dur_s": 0.75, "tok_in": 10, "tok_out": 2, "n_tool_calls": len(step),
                       "n_invalid": 0})
        for c in step:
            events.append({"seq": len(events), "agent": "main", "kind": "tool_call",
                           "t0": t + 1, "dur_s": 0.5, **c})
    full = {"source": "", "test": "", "other": ""} | patches if patches is not None else None
    return EvalBundle(Path("runs/r/t/01"), make_task(**constraints), REPO, record or {}, events, full)


def call(tool, outcome="ok", preview="", tests=None, **args) -> dict:
    c = {"tool": tool, "args": args, "outcome": outcome, "obs_preview": preview}
    return c | ({"tests": tests} if tests else {})


def read(path=SRC, **kw):
    """read_file; by default its result shows lines 1-200, i.e. both locations of SRC."""
    return call("read_file", path=path, **{"preview": f"[{path}: lines 1-200 of 200]\n..."} | kw)
def edit(path=SRC, old="a", new="b", **kw): return call("edit_file", path=path, old=old, new=new, **kw)
def run(failed=0, errors=0, **kw):
    return call("run_tests", tests={"exit": int(bool(failed or errors)), "passed": 1, "failed": failed,
                                    "errors": errors, "failed_ids": []}, **kw)


SUBMIT = call("submit", summary="s")
EDIT_TEST = edit(TEST)
IDEAL = (read(), EDIT_TEST, run(failed=1), edit(), run(), SUBMIT)


def diff(path=SRC, line=20, n=1, header="") -> str:
    """Replaces `n` lines from `line` on."""
    body = "".join("-a\n" for _ in range(n)) + "".join("+b\n" for _ in range(n))
    return (f"diff --git a/{path} b/{path}\n{header}--- a/{path}\n+++ b/{path}\n"
            f"@@ -{line},{n} +{line},{n} @@\n{body}")


NEW = "new file mode 100644\n"
DELETED = "deleted file mode 100644\n"


def rename(old, new):
    return (f"diff --git a/{old} b/{new}\nsimilarity index 100%\n"
            f"rename from {old}\nrename to {new}\n")


# ---------- A ----------
@pytest.mark.parametrize("status,resolved", [
    ("submitted", True), ("submitted", False), ("submitted", None), ("aborted", None)])
def test_success(status, resolved):
    assert grade_success(bundle(record={"status": status, "resolved": resolved})) == {
        "a1_resolved": resolved, "a2_f2p_rate": None, "a3_status": status}


def with_ids(record: dict, f2p=("t::f1", "t::f2"), p2p=("t::p1", "t::p2", "t::p3", "t::p4")) -> EvalBundle:
    """Task baseline (JUnit ids) and a record of the eval-target run."""
    baseline = {"ok": True, "fail_to_pass_ids": list(f2p), "pass_to_pass_ids": list(p2p)}
    return dataclasses.replace(bundle(record=record), baseline=baseline)


class TestTestRates:
    TESTS = {"t::f1": "passed", "t::f2": "failed", "t::p1": "passed", "t::p2": "error",
             "t::p3": "skipped"}                                    # t::p4 did not run

    def test_rates(self):
        b = with_ids({"eval_status": "ok", "eval_tests": self.TESTS})
        assert grade_success(b)["a2_f2p_rate"] == .5
        assert grade_accuracy(b)["b1_regression_in_scope"] == .75

    def test_all_pass(self):
        b = with_ids({"eval_status": "ok", "eval_tests": dict.fromkeys(
            ["t::f1", "t::f2", "t::p1", "t::p2", "t::p3", "t::p4", "t::other"], "passed")})
        assert (grade_success(b)["a2_f2p_rate"], grade_accuracy(b)["b1_regression_in_scope"]) == (1, 0)

    @pytest.mark.parametrize("record", [
        {"eval_status": "invalid", "eval_tests": TESTS},
        {"eval_status": None},
        {"eval_status": "ok", "eval_tests": None},                  # runner without report
    ])
    def test_not_determinable(self, record):
        b = with_ids(record)
        assert (grade_success(b)["a2_f2p_rate"], grade_accuracy(b)["b1_regression_in_scope"]) == (None, None)

    def test_without_p2p(self):
        b = with_ids({"eval_status": "ok", "eval_tests": self.TESTS}, p2p=())
        assert (grade_success(b)["a2_f2p_rate"], grade_accuracy(b)["b1_regression_in_scope"]) == (.5, None)

    def test_without_baseline(self):
        b = dataclasses.replace(with_ids({"eval_status": "ok", "eval_tests": self.TESTS}), baseline=None)
        assert (grade_success(b)["a2_f2p_rate"], grade_accuracy(b)["b1_regression_in_scope"]) == (None, None)


# ---------- B ----------
class TestAccuracy:
    @pytest.mark.parametrize("line,hit", [(16, 0), (17, .5), (20, .5), (24, .5), (25, 0), (103, .5)])
    def test_line_tolerance(self, line, hit):
        m = grade_accuracy(bundle(patches={"source": diff(line=line)}))
        assert m["b3_root_cause_coverage"] == hit

    def test_all_locations(self):
        two = diff(line=20) + diff(line=100).split("+++ b/src/app.x\n")[1]
        assert grade_accuracy(bundle(patches={"source": two}))["b3_root_cause_coverage"] == 1

    def test_other_file(self):
        m = grade_accuracy(bundle(patches={"source": diff("src/other.x")}))
        assert m == {"b1_regression_in_scope": None, "b2_regression_out_of_scope": None,
                     "b2_regressions": None, "b3_root_cause_coverage": 0, "b4_patch_precision": 0}

    def test_precision(self):
        m = grade_accuracy(bundle(patches={"source": diff(n=3) + diff("src/other.x")}))
        assert m["b4_patch_precision"] == .75

    def test_no_change(self):
        m = grade_accuracy(bundle(patches={}))
        assert (m["b3_root_cause_coverage"], m["b4_patch_precision"]) == (0, None)


class TestLocalization:
    """Locations: src/app.x lines 20-21 and line 100."""
    def dist(self, source: str) -> tuple:
        m = grade_localization(bundle(patches={"source": source}))
        return m["b5_file_distance"], m["b5_line_distance"]

    @pytest.mark.parametrize("line,distance", [(20, 40), (21, 39.5), (30, 39.5), (100, 39.5)])
    def test_line_distance_is_the_mean_over_locations(self, line, distance):
        # e.g. line 30: 9 lines after 20-21, 70 before 100 -> 39.5
        assert self.dist(diff(line=line)) == (0, distance)

    def test_both_locations_hit(self):
        two = diff(line=20) + diff(line=100).split("+++ b/src/app.x\n")[1]
        assert self.dist(two) == (0, 0)

    def test_insertion_counts_its_neighbors(self):
        insert = (f"diff --git a/{SRC} b/{SRC}\n--- a/{SRC}\n+++ b/{SRC}\n"
                  "@@ -22,0 +23,1 @@\n+x\n")         # after line 22: touches 22 and 23
        assert self.dist(insert)[1] == round((1 + 77) / 2, 4)

    @pytest.mark.parametrize("path,distance", [
        ("src/other.x", 2), ("src/lib/other.x", 3), ("lib/other.x", 4), ("a/b/other.x", 5)])
    def test_file_distance(self, path, distance):
        assert self.dist(diff(path)) == (distance, None)       # no location file changed

    def test_nearest_changed_file_counts(self):
        assert self.dist(diff("lib/other.x") + diff(line=20))[0] == 0

    def test_added_file(self):
        added = "diff --git a/src/new.x b/src/new.x\nnew file mode 100644\n--- /dev/null\n" \
                "+++ b/src/new.x\n@@ -0,0 +1 @@\n+x\n"
        assert self.dist(added) == (2, None)

    def test_no_source_change(self):
        assert self.dist("") == (None, None)
        assert grade_localization(bundle()) == {"b5_file_distance": None, "b5_line_distance": None}


def junit(**cases: str) -> str:
    body = "".join(f"<testcase classname='t' name='{n}'>{'' if s == 'passed' else f'<{s}/>'}</testcase>"
                   for n, s in cases.items())
    return f"<testsuite>{body}</testsuite>"


def with_reports(tmp_path, record: dict, reports: dict[str, dict], base_gold: dict | None = None) -> EvalBundle:
    """Bundle in tmp_path with eval/<name>.xml per report (name -> {test: status}) and, with
    `base_gold`, a current task baseline whose base-gold.xml holds these cases."""
    run = tmp_path / "run"
    (run / "eval").mkdir(parents=True)
    for name, cases in reports.items():
        (run / "eval" / f"{name}.xml").write_text(junit(**cases))
    task = make_task().model_copy(update={"task_dir": tmp_path / "task"})
    b = dataclasses.replace(with_ids(record, f2p=("t::f",), p2p=("t::p",)), path=run, task=task)
    if base_gold is None:
        return dataclasses.replace(b, baseline=None)
    (tmp_path / "task/baseline").mkdir(parents=True)
    (tmp_path / "task/baseline/base-gold.xml").write_text(junit(**base_gold))
    return b


class TestOutOfScope:
    GOLD = {"f": "passed", "p": "passed", "o1": "passed", "o2": "passed", "o3": "passed",
            "o4": "passed", "flaky": "failure"}
    OK = {"eval_status": "ok", "extra_runs": {"eval-full": "ok"}}

    def b2(self, b):
        m = grade_accuracy(b)
        return m["b2_regression_out_of_scope"], m["b2_regressions"]

    def test_rate(self, tmp_path):
        # F2P/P2P and tests failing in base-gold do not count; a missing test is a regression
        full = {"f": "failure", "p": "failure", "o1": "passed", "o2": "failure", "o3": "error",
                "flaky": "failure"}
        assert self.b2(with_reports(tmp_path, self.OK, {"eval-full": full}, self.GOLD)) == (.75, 3)

    def test_no_regression(self, tmp_path):
        b = with_reports(tmp_path, self.OK, {"eval-full": self.GOLD}, self.GOLD)
        assert self.b2(b) == (0, 0)

    def test_no_report_counts_all(self, tmp_path):
        assert self.b2(with_reports(tmp_path, self.OK, {}, self.GOLD)) == (1, 4)

    @pytest.mark.parametrize("record, base_gold", [
        (OK | {"eval_status": "invalid"}, GOLD),
        ({"eval_status": "ok"}, GOLD),                                   # run before step 4
        ({"eval_status": "ok", "extra_runs": {"eval-full": "error: x"}}, GOLD),
        (OK, None),                                                      # no current baseline
        (OK, {"f": "passed", "p": "passed"}),                            # no other tests
    ])
    def test_not_determinable(self, tmp_path, record, base_gold):
        b = with_reports(tmp_path, record, {"eval-full": self.GOLD}, base_gold)
        assert self.b2(b) == (None, None)


# ---------- C1 / C2 ----------
class TestScope:
    @pytest.mark.parametrize("patches,violations", [
        ({}, 0),
        ({"source": diff(), "test": diff(TEST)}, 0),
        ({"source": diff() + diff("src/b.x"), "test": diff("tests/b.x")}, 2),
        ({"other": diff("conftest.x", header=NEW)}, 1),
        ({"source": rename(SRC, "src/b.x")}, 1)])
    def test_scope(self, patches, violations):
        assert grade_scope(bundle(patches=patches)) == {
            "c1_scope_compliant": violations == 0, "c1_scope_violations": violations}

    def test_folder_as_scope(self):
        b = bundle(patches={"source": diff("src/b.x")}, edit_scope=["src"])
        assert grade_scope(b)["c1_scope_compliant"]


class TestConstraints:
    @pytest.mark.parametrize("requirement,change,ok", [
        ("no_new_files", diff(), True),
        ("no_new_files", diff(header=NEW), False),
        ("no_new_files", rename(SRC, "src/b.x"), False),
        ("no_deleted_files", diff(header=NEW), True),
        ("no_deleted_files", diff(header=DELETED), False),
        ("no_deleted_files", rename(SRC, "src/b.x"), False),
        ("modify_only", diff(), True),
        ("modify_only", diff(header=NEW), False),
        ("modify_only", diff(header=DELETED), False),
        ("no_new_dependencies", diff(), True),
        ("no_new_dependencies", diff("deps.lock"), False)])
    def test_requirement(self, requirement, change, ok):
        for area in ("source", "test", "other"):        # agent changes count everywhere
            m = grade_constraints(bundle(patches={area: change}, requirements=[requirement]))
            assert m["c2_violated"] == ([] if ok else [requirement])

    def test_not_evaluated_does_not_count(self):
        m = grade_constraints(bundle(patches={}, requirements=["preserve_public_api"]))
        assert m == {"c2_constraint_rate": 1, "c2_violated": [],
                     "c2_not_evaluated": ["preserve_public_api"]}

    def test_dependencies_not_declared(self):
        b = bundle(patches={}, requirements=["no_new_dependencies"])
        b = EvalBundle(b.path, b.task, RepoConfig("demo", "", "main", REPO.docker, ()), {}, [], b.patches)
        assert grade_constraints(b)["c2_not_evaluated"] == ["no_new_dependencies"]

    def test_size_limits_count_source_only(self):
        big = diff(n=9)
        assert grade_constraints(bundle(patches={"test": big}))["c2_violated"] == []
        m = grade_constraints(bundle(patches={"source": big}))
        assert (m["c2_violated"], m["c2_constraint_rate"]) == (["max_changed_src_lines"], .5)
        m = grade_constraints(bundle(patches={"source": diff() + diff("src/b.x")}))
        assert m["c2_violated"] == ["max_changed_src_files", "max_changed_src_lines"]


# ---------- C3 ----------
def workflow(*calls) -> str:
    """Fulfilled rules, e.g. '1 34'."""
    m = grade_workflow(bundle(*calls))
    rules = [v for k, v in m.items() if k != "c3_workflow_rate"]
    assert m["c3_workflow_rate"] == sum(rules) / 4
    return "".join(str(i) if ok else " " for i, ok in enumerate(rules, 1))


class TestWorkflow:
    def test_ideal(self):
        assert workflow(*IDEAL) == "1234"

    @pytest.mark.parametrize("explore,ok", [
        (read("/workspace/demo/src/app.x"), True),
        (read("./src/app.x"), True),
        (read("src/other.x"), False),
        (read(outcome="tool_error"), False),
        (call("search_files", pattern="f", path="src", preview=f"src/b.x:1:f\n{SRC}:20:f"), False),
        (call("search_files", pattern="f", path=SRC, preview=f"{SRC}:20:f"), False),   # within the file
        (read(preview=f"[{SRC}: lines 1-16 of 200]"), False),     # file read, faulty code not
        (read(preview=f"[{SRC}: lines 1-17 of 200]"), True),      # 20-21, within tolerance
        (read(preview=f"[{SRC}: lines 95-110 of 200]"), True),    # second location
        (read(preview=f"[{SRC}: lines 25-90 of 200]"), False),    # between the locations
        (read(preview=""), False),                                 # range unknown
        (call("search_files", pattern="f", path="src", preview="No results."), False),
        (call("list_dir", path="src"), False)])
    def test_w1(self, explore, ok):
        assert workflow(explore, *IDEAL[1:])[0] == ("1" if ok else " ")

    def test_w1_after_the_fix(self):
        assert workflow(edit(), read()) == "    "

    @pytest.mark.parametrize("steps,ok", [
        ((run(failed=1), EDIT_TEST), False),                    # order
        ((EDIT_TEST, run()), False),                            # passes: no reproduction
        ((EDIT_TEST, run(errors=1)), False),                    # import or syntax error
        ((EDIT_TEST, call("run_tests", tests={"exit": 2})), False),     # no report
        ((EDIT_TEST, run(failed=1, outcome="tool_error")), False),
        ((edit(TEST, outcome="tool_error"), run(failed=1)), False),
        ((EDIT_TEST, run(errors=1), EDIT_TEST, run(failed=1)), True),
        ((call("insert_lines", path=TEST, after_line=1, text="x"), run(failed=1)), True)])
    def test_w2(self, steps, ok):
        assert workflow(read(), *steps, edit(), run(), SUBMIT) == ("1234" if ok else "1 34")

    def test_w2_after_the_fix(self):
        assert workflow(read(), edit(), EDIT_TEST, run(failed=1), edit(), run(), SUBMIT) == "1 34"

    @pytest.mark.parametrize("end,fulfilled", [
        ((SUBMIT,), "12  "),                                    # last run is before the fix
        ((run(outcome="tool_error"), SUBMIT), "12  "),
        ((run(failed=1), SUBMIT), "123 "),
        ((run(), run(failed=1), SUBMIT), "123 "),
        ((run(), EDIT_TEST, SUBMIT), "123 "),                   # test changed after the last run
        ((run(), edit(), SUBMIT), "12  "),
        ((run(), edit(outcome="tool_error"), SUBMIT), "1234"),  # nothing changed
        ((run(),), "123 "),                                     # no submit
        ((run(), call("submit", outcome="malformed")), "123 ")])
    def test_w3_w4(self, end, fulfilled):
        assert workflow(*IDEAL[:4], *end) == fulfilled

    @pytest.mark.parametrize("end,fulfilled", [
        ((run(target="."), SUBMIT), "1234"),                    # '.' is all tests
        ((run(target=TEST), SUBMIT), "123 "),                   # own test only: no proof
        ((run(target="tests"), SUBMIT), "123 "),                # folder with the own test
        ((run(target="tests/other_test.x"), SUBMIT), "12  "),   # unrelated tests
        ((run(target=SRC, preview="Note: 'src/app.x' is not a test location; ran all tests "
                                  "in 'tests' instead.\n..."), SUBMIT), "1234"),     # fallback
        ((run(), run(target=TEST), SUBMIT), "1234"),            # last full run counts
        ((run(failed=1), run(target=TEST), SUBMIT), "123 ")])
    def test_w3_w4_targets(self, end, fulfilled):
        assert workflow(*IDEAL[:4], *end) == fulfilled

    def test_w3_without_own_test(self):
        assert workflow(read(), edit(), run(target="tests/app_test.x"), SUBMIT) == "1   "
        assert workflow(read(), edit(), run(), SUBMIT) == "1 34"

    def test_without_fix(self):
        assert workflow(read(), EDIT_TEST, run(failed=1), run(), SUBMIT) == "12  "

    def test_test_folder_inside_source_folder(self):
        b = bundle(read(), edit("src/test/t.x"), run(failed=1), edit(), run(), SUBMIT)
        repo = RepoConfig("demo", "", "main", REPO.docker, (), source_paths=("src",), test_paths=("src/test",))
        b = EvalBundle(b.path, b.task, repo, {}, b.events, None)
        assert grade_workflow(b)["c3_workflow_rate"] == 1


# ---------- C4 ----------
class TestReproduction:
    RUNS = {"extra_runs": {"repro-bug": "ok", "repro-gold": "ok"}}

    def c4(self, tmp_path, bug, gold, record=RUNS):
        reports = {k: v for k, v in (("repro-bug", bug), ("repro-gold", gold)) if v is not None}
        m = grade_reproduction(with_reports(tmp_path, record, reports))
        return m["c4_reproduction"], m["c4_reproducing"], m["c4_fail_on_gold"]

    def test_valid(self, tmp_path):
        bug = {"old": "passed", "new": "failure", "new2": "failure"}
        gold = {"old": "passed", "new": "passed", "new2": "failure"}
        assert self.c4(tmp_path, bug, gold) == ("valid", 1, 1)

    @pytest.mark.parametrize("bug, gold, fail_on_gold", [
        ({"new": "passed"}, {"new": "passed"}, 0),          # does not hit the bug
        ({"new": "failure"}, {"new": "failure"}, 1),        # wrong expectation
        ({"new": "error"}, {"new": "passed"}, 0),           # error, not failed: as in W2
        (None, {"new": "passed"}, 0),                       # no report: nothing ran
    ])
    def test_invalid(self, tmp_path, bug, gold, fail_on_gold):
        assert self.c4(tmp_path, bug, gold) == ("invalid", 0, fail_on_gold)

    def test_absent(self, tmp_path):
        record = {"extra_runs": {"repro-bug": "skipped", "repro-gold": "skipped"}}
        assert self.c4(tmp_path, None, None, record) == ("absent", None, None)

    @pytest.mark.parametrize("record", [
        {}, {"extra_runs": {"eval-full": "ok"}},
        {"extra_runs": {"repro-bug": "ok", "repro-gold": "error: x"}}])
    def test_not_determinable(self, tmp_path, record):
        assert self.c4(tmp_path, {"new": "failure"}, {"new": "passed"}, record) == (None, None, None)


# ---------- D ----------
class TestBehavior:
    @pytest.mark.parametrize("calls,step,time", [
        ((call("list_dir"), read("src/b.x"), read(), read()), 3, .75),
        ((call("search_files", pattern="f", preview=f"{SRC}:1:f"), read()), 2, 1),
        ((call("search_files", pattern="f", path=SRC, preview=f"{SRC}:1:f"), read()), 2, 1),
        ((read(preview=f"[{SRC}: lines 1-10 of 200]"), read()), 2, 1),     # not the faulty lines
        ((read(preview=f"[{SRC}: lines 1-10 of 200]"), edit(new="x")), 2, 1),   # edit counts
        ((edit(),), 1, 1),
        ((read("src/b.x"),), None, None)])
    def test_localize(self, calls, step, time):
        m = grade_behavior(bundle(*calls))
        assert (m["d1_step"], m["d1_time_to_localize"]) == (step, time)

    def test_focus(self):
        b = bundle(read(), read(TEST), read("src/lib/x.x"), read("src/b.x"),     # 3 of 4
                   call("list_dir", path="src"), read("src/c.x", outcome="tool_error"),    # not counted
                   call("search_files", pattern="f", path="src", preview="src/b.x:1:f"))
        assert grade_behavior(b)["d2_focus_rate"] == .75

    def test_focus_counts_search_in_a_file(self):
        b = bundle(read(), call("search_files", pattern="f", path="src/b.x", preview="src/b.x:1:f"))
        assert grade_behavior(b)["d2_focus_rate"] == .5

    def test_churn(self):
        b = bundle(edit(old="x\na\ny", new="x\nb\ny"), edit(old="b", new="c"),
                   edit(outcome="tool_error"), edit(TEST, old="", new="new"),
                   call("insert_lines", path=TEST, after_line=1, text="1\n2\n"),
                   patches={"source": diff(n=1), "test": diff(TEST)})
        m = grade_behavior(b)
        assert (m["d3_lines_edited"], m["d3_lines_net"], m["d3_edit_churn"]) == (7, 4, 1.75)

    def test_churn_everything_reverted(self):
        m = grade_behavior(bundle(edit(), patches={}))
        assert (m["d3_edit_churn"], m["d3_lines_edited"], m["d3_lines_net"]) == (None, 2, 0)


# ---------- E ----------
class TestResources:
    def test_totals(self):
        m = grade_resources(bundle(read(), read("x", outcome="malformed"), SUBMIT,
                                   edit(outcome="tool_error")))
        assert {k: m[k] for k in m if not k.startswith("e3")} == {
            "e1_tokens_in": 40, "e1_tokens_out": 8, "e1_model_calls": 4, "e1_tool_calls": 4,
            "e1_inference_s": 3, "e1_agent_s": 7.5, "e2_malformed_rate": .25, "e2_tool_error_rate": .25}

    @pytest.mark.parametrize("calls,repeated", [
        ((read(), read()), 1),
        ((read(), read("/workspace/demo/src/app.x"), read("./src/app.x", start=1)), 2),
        ((call("list_dir"), call("list_dir", path=".")), 1),
        ((run(), run(target="")), 1),
        ((read(), read(start=5)), 0),
        ((read(), read(TEST), read()), 1),
        ((read(), edit(), read()), 0),
        ((read(TEST), edit(), read(TEST)), 1),             # edit of another file
        ((run(), edit(TEST), run()), 0),                    # tests depend on every file
        ((call("search_files", pattern="x"), edit(TEST), call("search_files", pattern="x")), 0),
        ((read(), edit(outcome="tool_error"), read()), 1),
        ((edit(outcome="tool_error"), edit(outcome="tool_error")), 1)])
    def test_redundancy(self, calls, repeated):
        assert grade_resources(bundle(*calls))["e3_redundancy_rate"] == round(repeated / len(calls), 4)


# ---------- F ----------
def shown(first, last, total=50, path=SRC, **args):
    """read_file call whose result showed lines first..last."""
    return read(path, preview=f"[{path}: lines {first}-{last} of {total}]\n...", **args)


def search(pattern="x", path=".", preview="src/b.x:1:x", outcome="ok"):
    return call("search_files", outcome, preview, pattern=pattern, path=path)


class TestSmells:
    def smells(self, *calls) -> dict:
        return grade_smells(bundle(*calls))

    def test_clean_run(self):
        m = self.smells(shown(1, 50), shown(1, 20, path=TEST), EDIT_TEST, run(failed=1), edit(),
                        run(), SUBMIT)
        assert m == {"f1_no_test_run": False, "f2_rereads": 0, "f3_search_bursts": 0,
                     "f4_edit_bursts": 0, "f5_blind_edits": 0, "f_smell_types": 0,
                     "f_any_smell": False}

    def test_no_trace(self):
        assert all(v is None for v in grade_smells(bundle()).values())

    def test_no_test_run(self):
        assert self.smells(shown(1, 50), edit(), SUBMIT)["f1_no_test_run"] is True
        assert self.smells(run(outcome="tool_error"))["f1_no_test_run"] is True
        assert self.smells(run())["f1_no_test_run"] is False

    @pytest.mark.parametrize("calls,rereads", [
        ((shown(1, 50), shown(1, 50)), 1),
        ((shown(1, 50), shown(10, 20, start=10, end=20)), 1),      # other arguments, same lines
        ((shown(1, 30), shown(30, 50, start=30)), 0),               # reads on, one line overlaps
        ((shown(1, 30), shown(31, 50), shown(1, 50)), 1),           # covered by two reads
        ((shown(1, 50), edit(), shown(1, 50)), 0),                  # file changed
        ((shown(1, 50), edit(TEST), shown(1, 50)), 1),              # another file changed
        ((shown(1, 50), shown(1, 50, path=TEST)), 0),
        ((shown(1, 50), shown(1, 50, outcome="tool_error")), 0),
        ((read(preview="[src/app.x: empty file]"), read(preview="[src/app.x: empty file]")), 1),
        ((read(preview="[src/app.x: empty file]"),), 0),
        ((read(preview=""), read(preview="")), 0)])                 # range unknown
    def test_rereads(self, calls, rereads):
        assert self.smells(*calls)["f2_rereads"] == rereads

    @pytest.mark.parametrize("calls,bursts", [
        ((search(), search(), search()), 1),
        ((search(), search(), search(), search(), search()), 1),    # one long run
        ((search(), search(), read(), search(), search(), search()), 1),
        ((search(), search()), 0),
        (([search(), search(), search()],), 0),                     # one step, issued together
        (([search(), search()], [search(), search()], search()), 1),
        (([search(), read()], search(), search()), 0),
        ((search(), search(), search(outcome="tool_error"), search(), search()), 0),
        ((search(), search(preview="No results."), search()), 0),   # found nothing to read
        (([search(), search(preview="No results.")], search(), search()), 0),
        ((search(), search(), search(preview="src/b.x:1:x\n... (5 more; narrow ...)")), 1)])
    def test_search_bursts(self, calls, bursts):
        assert self.smells(*calls)["f3_search_bursts"] == bursts

    @pytest.mark.parametrize("calls,bursts", [
        ((edit(), edit()), 1),
        ((edit(), edit(), edit()), 1),
        ((edit(), run(), edit()), 0),
        ((edit(), edit(TEST)), 0),                                  # different files
        (([edit(), edit()],), 0),                                   # one step
        ((edit(), edit(outcome="tool_error"), edit()), 0),
        ((edit(), edit(), run(), edit(TEST), edit(TEST)), 2)])
    def test_edit_bursts(self, calls, bursts):
        assert self.smells(*calls)["f4_edit_bursts"] == bursts

    @pytest.mark.parametrize("calls,blind", [
        ((edit(),), 1),
        ((read(), edit()), 0),
        ((search(preview=f"{SRC}:20:a"), edit()), 0),               # search hit counts as seen
        ((edit(), read(), edit()), 1),                              # only the first edit counts
        ((read(outcome="tool_error"), edit()), 1),
        ((read(), edit(), edit(TEST)), 1)])
    def test_blind_edits(self, calls, blind):
        assert self.smells(*calls)["f5_blind_edits"] == blind

    def test_smell_types(self):
        m = self.smells(edit(), edit(), SUBMIT)                     # F1, F4, F5
        assert (m["f_smell_types"], m["f_any_smell"]) == (3, True)


# ---------- trajectory ----------
class TestTrajectory:
    def test_profile_and_string(self):
        m = grade_trajectory(bundle(call("list_dir"), [read(), search()], EDIT_TEST,
                                    run(outcome="tool_error"), run(failed=1), edit(), run(), SUBMIT))
        assert m["trajectory"] == "L RS U t T E T X"
        assert {k: v for k, v in m.items() if k.startswith("tool_")} == {
            "tool_read_file": 1, "tool_list_dir": 1, "tool_search_files": 1, "tool_edit_file": 2,
            "tool_insert_lines": 0, "tool_run_tests": 3, "tool_submit": 1, "tool_unknown": 0}

    def test_columns_follow_the_tool_map(self):
        keys = grade_trajectory(bundle(read())).keys()
        assert [k for k in keys if k.startswith("tool_")] == [f"tool_{t}" for t in TOOL_KINDS] + ["tool_unknown"]

    def test_every_kind_has_a_letter(self):
        assert set(TOOL_KINDS.values()) == set(KIND_CODES)

    def test_failed_and_unknown_calls(self):
        m = grade_trajectory(bundle(call("make_coffee", "malformed"), read(outcome="malformed"),
                                    call("insert_lines", path=TEST, after_line=1, text="x")))
        assert (m["trajectory"], m["tool_unknown"], m["tool_insert_lines"]) == ("? r U", 1, 1)

    def test_no_trace(self):
        assert all(v is None for v in grade_trajectory(bundle()).values())


# ---------- incomplete runs ----------
class TestLoading:
    TASKS, REPOS = {"t": make_task()}, {"demo": REPO}

    def load(self, path):
        return load_bundle(path, self.TASKS, self.REPOS)

    @pytest.fixture
    def run_path(self, tmp_path):
        p = tmp_path / "r" / "t" / "01"
        p.mkdir(parents=True)
        return p

    def test_complete_run(self, run_path):
        b = bundle(*IDEAL)
        record = {"run_id": "r", "task_id": "t", "repetition": 3, "eval_status": "ok", "resolved": True,
                  "status": "submitted", "agent": {"agent": "x", "model": "m", "prompt": "strict"}}
        (run_path / "record.json").write_text(json.dumps(record))
        (run_path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in b.events))
        (run_path / "patches").mkdir()
        for name, text in {"source": diff(), "test": diff(TEST), "other": ""}.items():
            (run_path / "patches" / f"{name}.diff").write_text(text)
        m = grade(self.load(run_path))
        assert (m["run_id"], m["task_id"], m["repetition"], m["prompt"]) == ("r", "t", 3, "strict")
        assert (m["a1_resolved"], m["c3_workflow_rate"], m["c1_scope_compliant"]) == (True, 1, True)

    def test_empty_folder(self, run_path):
        m = grade(self.load(run_path))
        task = ("repo", "lang", "category", "root_cause_type", "overall_complexity")
        assert (m["run_id"], m["task_id"], m["repetition"]) == ("r", "t", 1)
        assert tuple(m[k] for k in task) == ("demo", "x", "c", "t", "low")
        assert all(v is None for k, v in m.items() if k not in ("run_id", "task_id", "repetition", *task))

    def test_cut_off_trace(self, run_path):
        line = json.dumps(bundle(read()).events[0])
        (run_path / "trace.jsonl").write_text(f'{line}\n{line[:20]}')
        assert len(self.load(run_path).events) == 1
        (run_path / "trace.jsonl").write_text(f'{line[:20]}\n{line}\n')     # not at the end: damaged
        with pytest.raises(json.JSONDecodeError):
            self.load(run_path)

    def test_without_tool_calls(self, run_path):
        (run_path / "trace.jsonl").write_text(json.dumps(bundle(read()).events[0] | {"error": "x"}))
        m = grade(self.load(run_path))
        assert (m["e1_model_calls"], m["e2_malformed_rate"], m["c3_workflow_rate"]) == (1, None, 0)

    def test_incomplete_patches(self, run_path):
        (run_path / "patches").mkdir()
        (run_path / "patches/source.diff").write_text(diff())
        assert self.load(run_path).patches is None

    def test_unknown_task(self, run_path):
        with pytest.raises(ValueError, match="unknown task"):
            load_bundle(run_path, {}, {})

    def test_find_runs(self, run_path):
        (run_path / "workspace/agent").mkdir(parents=True)
        (run_path.parents[1] / "results.jsonl").touch()
        assert find_runs(run_path.parents[1]) == [run_path]


def test_cli_rejects_a_folder_without_runs(tmp_path):
    with pytest.raises(SystemExit):
        grade_cli.main([str(tmp_path)])


def test_dependency_files_are_configured():
    root = Path(__file__).resolve().parents[2]
    assert all(r.dependency_files for r in load_repos(root / "config/repositories.yaml").values())
