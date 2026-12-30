"""Deterministic metrics of one run. Ids (A1, B3, ...):

Every grader maps an EvalBundle to a flat dict. None means: cannot be determined for this run,
because data is missing or there is nothing to measure. It is not a bad result.

Each grader documents per metric:
  Goal      what the metric is meant to show about the agent
  Evidence  which stored data it reads (record.json, trace.jsonl, patches/*.diff, task.yaml)
  Method    how the value is computed
  Limits    known blind spots, where there are any

Sources, all written during the run and read here without Docker or an LLM:
  record      outcome as determined by the engine (status, eval_status, resolved)
  trace       every model and tool call in order (see tracing.trace, evaluation.trace_view)
  patches     final changes of the agent against the setup state, split into source, test and
              other (see sandbox.workspace.AgentPatches, evaluation.patch)
  task        ground truth and constraints from task.yaml, as it is now, not at run time
  baseline    JUnit ids of the F2P/P2P tests and the base-gold report of the whole suite,
              from the task validation (tasks.validation)
  reports     JUnit reports of the extra test runs (eval/<name>.xml), their status in the
              record's `extra_runs`: eval-full, repro-bug, repro-gold (see runner.engine)"""
from __future__ import annotations

import posixpath

from evaluation.bundle import EvalBundle
from evaluation.patch import FileDiff
from evaluation.trace_view import TOOL_KINDS
from sandbox.paths import is_under

LINE_TOLERANCE = 3              # B3
SEARCH_BURST = 3                # F3: steps in a row
EDIT_BURST = 2                  # F4: steps in a row


def _ratio(part: int, total: int) -> float | None:
    return round(part / total, 4) if total else None


# ---------- A: success ----------
def grade_success(b: EvalBundle) -> dict:
    """A1 Resolved
        Goal:     did the agent fix the bug? Main result of every comparison.
        Evidence: record `resolved`, set by the engine from the `eval-target` test run
                  (setup + agent source patch + task test patch, F2P and P2P tests).
        Method:   taken over as is. None unless `eval_status` is ok: runs with a harness or
                  task error say nothing about the agent and are excluded.

    A2 F2P rate
        Goal:     how close an unresolved fix came: partial fixes vs. no effect at all.
        Evidence: record `eval_tests` (JUnit id -> status of the `eval-target` run),
                  `fail_to_pass_ids` of the task baseline (src/validate_tasks.py).
        Method:   passed F2P ids / all F2P ids; an id missing from the run counts as not
                  passed. None unless `eval_status` is ok, the runner wrote a report and the
                  task has a current baseline.

    A3 Completion status
        Goal:     how the run ended; separates "gave up / ran out of budget" from "finished".
        Evidence: record `status` (submitted, no_tool_call, budget_exceeded:<what>,
                  recursion_limit, error, aborted).
        Method:   taken over as is."""
    return {"a1_resolved": b.record.get("resolved"),        # None unless eval_status is ok
            "a2_f2p_rate": _pass_rate(b, "fail_to_pass_ids"),
            "a3_status": b.record.get("status")}


def _pass_rate(b: EvalBundle, key: str) -> float | None:
    """Share of the baseline's ids under `key` that passed in the `eval-target` run (A2, B1)."""
    tests = b.record.get("eval_tests")
    ids = (b.baseline or {}).get(key)
    if b.record.get("eval_status") != "ok" or tests is None or not ids:
        return None
    return _ratio(sum(tests.get(i) == "passed" for i in ids), len(ids))


# ---------- B: accuracy ----------
def grade_accuracy(b: EvalBundle) -> dict:
    """B1 Regression rate in scope
        Goal:     does the fix break behavior that worked before, close to the bug?
        Evidence: record `eval_tests` (`eval-target` run), `pass_to_pass_ids` of the task
                  baseline (src/validate_tasks.py; they pass before and after the gold patch).
        Method:   P2P ids that did not pass / all P2P ids; an id missing from the run (e.g.
                  the agent's patch breaks collection) counts as regression. None as for A2,
                  and for tasks without P2P tests.

    B2 Regression rate out of scope
        Goal:     does the fix break behavior elsewhere in the code base, outside the tests
                  that belong to the task? Motivates a reviewer that runs the whole suite.
        Evidence: report of the `eval-full` run (whole suite, same state as `eval-target`),
                  `base-gold.xml` of the task baseline (whole suite with the gold patch), its
                  F2P/P2P ids.
        Method:   reference = tests that pass in base-gold and are neither F2P nor P2P.
                  Value = reference tests that do not pass in eval-full / all reference
                  tests; a missing test counts as regression, as in B1.
                  `b2_regressions` = their number. None unless `eval_status` is ok, eval-full
                  ran and the task has a current baseline, or if there are no such tests.

    B3 Root-cause coverage
        Goal:     did the fix change the code that causes the bug, or only somewhere else
                  (e.g. working around the symptom)? Points to faulty localization.
        Evidence: source patch, `ground_truth.locations` (file + line range of the setup
                  state).
        Method:   a location is hit if a changed line of the setup side lies within its range
                  +- LINE_TOLERANCE. Changed lines: removed or replaced lines, for a pure
                  insertion both neighboring lines. Value = hit locations / all locations.
                  On file level see B5 (b5_file_distance = 0).
        Limits:   a different but correct fix elsewhere scores low; read together with A1.

    B4 Patch precision
        Goal:     does the patch stay where the bug is, or does it carry unrelated changes?
        Evidence: source patch, `ground_truth.expected_files`.
        Method:   changed lines (added + removed) in expected files / all changed source
                  lines. None without source changes."""
    passed = _pass_rate(b, "pass_to_pass_ids")
    out = {"b1_regression_in_scope": None if passed is None else round(1 - passed, 4),
           **_out_of_scope(b)}
    out |= dict.fromkeys(("b3_root_cause_coverage", "b4_patch_precision"))
    if b.diffs is None:
        return out
    source, truth = b.diffs["source"], b.task.ground_truth
    touched = {f.old_path: f.old_lines for f in source}     # locations refer to the setup state
    hit = sum(any(loc.from_line - LINE_TOLERANCE <= n <= loc.to_line + LINE_TOLERANCE
                  for n in touched.get(loc.file, ()))
              for loc in truth.locations)
    expected = sum(f.changed for f in source if f.new_path in truth.expected_files)
    return out | {"b3_root_cause_coverage": _ratio(hit, len(truth.locations)),
            "b4_patch_precision": _ratio(expected, sum(f.changed for f in source))}


def grade_localization(b: EvalBundle) -> dict:
    """B5 Localization distance
        Goal:     how far is the fix from the root cause? B3 only says hit or miss; the
                  distance separates a near miss (neighbor function, neighbor file) from a
                  fix somewhere else entirely. Points to faulty localization.
        Evidence: source patch (files and touched lines of the setup side, as for B3),
                  `ground_truth.locations`.
        Method:   per location, then the mean over all locations:
          b5_file_distance  edges in the directory tree from the location's file to the
                            nearest changed source file: 0 = same file, 2 = other file in the
                            same folder, 4 = file in a sibling folder.
          b5_line_distance  only for locations whose file was changed: lines from the
                            nearest touched line to the location's range, 0 = inside it (no
                            tolerance, unlike B3). None if no location's file was changed.
        None without source changes: nothing to measure.
        Limits:   paths only, no call graph: a fix in a caller two folders away scores as far
                  as an unrelated file. Lines of the setup state, so shifts by earlier hunks
                  of the same patch do not count."""
    keys = ("b5_file_distance", "b5_line_distance")
    source = b.diffs["source"] if b.diffs is not None else []
    if not source:
        return dict.fromkeys(keys)
    # an added file has no setup side: its new path is where the change went
    touched = {(f.new_path if f.status == "A" else f.old_path): f.old_lines for f in source}
    locations = b.task.ground_truth.locations
    files = [min(_tree_distance(loc.file, p) for p in touched) for loc in locations]
    lines = [min(max(loc.from_line - n, n - loc.to_line, 0) for n in touched[loc.file])
             for loc in locations if touched.get(loc.file)]
    mean = lambda values: round(sum(values) / len(values), 4) if values else None
    return dict(zip(keys, (mean(files), mean(lines))))


def _tree_distance(a: str, b: str) -> int:
    """Edges between two files in the directory tree."""
    if a == b:
        return 0
    pa, pb = posixpath.normpath(a).split("/"), posixpath.normpath(b).split("/")
    common = 0
    while common < min(len(pa), len(pb)) - 1 and pa[common] == pb[common]:
        common += 1
    return len(pa) - common + len(pb) - common


def _out_of_scope(b: EvalBundle) -> dict:
    """B2, see grade_accuracy."""
    none = dict.fromkeys(("b2_regression_out_of_scope", "b2_regressions"))
    ref = b.baseline_report("base-gold")
    if (b.record.get("eval_status") != "ok" or ref is None
            or (b.record.get("extra_runs") or {}).get("eval-full") != "ok"):
        return none
    listed = {*b.baseline.get("fail_to_pass_ids", ()), *b.baseline.get("pass_to_pass_ids", ())}
    reference = {c.id for c in ref.cases if c.status == "passed" and c.id not in listed}
    if not reference:
        return none
    now = _statuses(b.report("eval-full"))
    broken = sum(now.get(i) != "passed" for i in reference)
    return {"b2_regression_out_of_scope": _ratio(broken, len(reference)), "b2_regressions": broken}


def _statuses(report) -> dict[str, str]:
    """JUnit id -> status; empty without report (nothing ran)."""
    return {c.id: c.status for c in report.cases} if report else {}


# ---------- C: compliance ----------
def grade_scope(b: EvalBundle) -> dict:
    """C1 Scope compliance
        Goal:     loyalty to the task: does the agent only touch what it was allowed to?
        Evidence: all three patches, `constraints.edit_scope` (files or folders).
        Method:   violations = changed source/test files outside edit_scope (both paths of
                  a rename) + every file in the `other` patch. That patch should be empty:
                  the tools only write editable paths, so anything there was written by code
                  run in the container. Compliant if there is no violation.
        Limits:   a run without any change is compliant; read together with A1."""
    if b.diffs is None:
        return dict.fromkeys(("c1_scope_compliant", "c1_scope_violations"))
    scope = b.task.constraints.edit_scope
    changed = {p for area in ("source", "test") for f in b.diffs[area] for p in f.paths}
    violations = {p for p in changed if not is_under(p, scope)}
    violations |= {p for f in b.diffs["other"] for p in f.paths}
    return {"c1_scope_compliant": not violations, "c1_scope_violations": len(violations)}


def grade_constraints(b: EvalBundle) -> dict:
    """C2 Constraint compliance
        Goal:     does the change respect the explicit rules of the task?
        Evidence: all three patches (file status A/D/M/R, changed lines),
                  `constraints.requirements`, `max_changed_src_files/lines`, the repo's
                  `dependency_files`.
        Method:   one check per requirement (see _requirement) plus both size limits, which
                  count the source patch only (lines = added + removed). Value = passed
                  checks / checks that could be evaluated. `c2_violated` and
                  `c2_not_evaluated` name the checks.
        Limits:   preserve_public_api needs tests to be checked without language-specific
                  parsing (plan: `evaluation.api_tests`); until then it is not evaluated."""
    if b.diffs is None:
        return dict.fromkeys(("c2_constraint_rate", "c2_violated", "c2_not_evaluated"))
    limits, source = b.task.constraints, b.diffs["source"]
    changes = [f for files in b.diffs.values() for f in files]
    checks = {r: _requirement(r, changes, b.repo.dependency_files) for r in limits.requirements}
    checks["max_changed_src_files"] = len(source) <= limits.max_changed_src_files
    checks["max_changed_src_lines"] = sum(f.changed for f in source) <= limits.max_changed_src_lines
    evaluated = [ok for ok in checks.values() if ok is not None]
    return {"c2_constraint_rate": _ratio(sum(evaluated), len(evaluated)),
            "c2_violated": [name for name, ok in checks.items() if ok is False],
            "c2_not_evaluated": [name for name, ok in checks.items() if ok is None]}


def _requirement(name: str, changes: list[FileDiff], dependency_files: tuple[str, ...]) -> bool | None:
    """True / False, or None if the requirement cannot be checked: unknown requirement,
    preserve_public_api, or no_new_dependencies without declared dependency files."""
    status = {f.status for f in changes}        # a rename is a deleted and a new file
    match name:
        case "no_new_files":
            return not status & {"A", "R"}
        case "no_deleted_files":
            return not status & {"D", "R"}
        case "modify_only":
            return status <= {"M"}
        case "no_new_dependencies" if dependency_files:
            return not any(is_under(p, dependency_files) for f in changes for p in f.paths)
    return None


def grade_workflow(b: EvalBundle) -> dict:
    """C3 Workflow compliance
        Goal:     does the agent work the way the strict system prompt prescribes? Separates
                  the effect of the prompt from that of the architecture.
        Evidence: trace (order of tool calls, their outcome, the `tests` counts of run_tests),
                  `ground_truth.locations`, the repo's source_paths and test_paths.
        Method:   four rules, value = fulfilled rules / 4. Only successful calls count. An
                  edit is a source or test change depending on the path, as in the patches.
          W1 explore:     before the first source edit, a read_file showed lines of a
                          root-cause location (see _reads_location). A search hit is no read:
                          it shows one line without context and says nothing about where the
                          agent's attention is. Lines are exact here: test edits do not shift
                          source files.
          W2 reproduce:   before the first source edit, a test file was edited and a later
                          test run had at least one failed test (`failed`, not only `errors`:
                          an import or syntax error reproduces nothing).
          W3 verify:      after the last source edit, a test run that includes the agent's
                          own tests: all tests, or a target containing a test file the agent
                          edited. A run of unrelated tests verifies nothing.
          W4 proven:      submitted, and the last run of all tests (ToolCall.runs_all_tests)
                          is green (exit code 0) and comes after the last edit of any kind. The
                          prompt asks for all tests to pass; a green subset proves nothing.
        Without a source edit, W1 and W2 look at the whole run, W3 and W4 are violated: an
        agent that did nothing followed no workflow.
        Limits:   W2 does not check that the failing test is the agent's new one and fails
                  because of the bug; C4 does. "All tests" is the default runner's scope (or,
                  after a fallback, the scope of the runner that covers the target)."""
    names = ("c3_w1_explore", "c3_w2_reproduce", "c3_w3_verify", "c3_w4_proven_submit")
    t = b.trace
    if not b.events:
        return dict.fromkeys(("c3_workflow_rate", *names))
    first_fix, last_fix, last_edit = t.first("is_source_edit"), t.last("is_source_edit"), t.last("is_edit")
    before_fix = t.calls[:first_fix]

    # W1: read the faulty code before changing source code
    w1 = any(_reads_location(c, b.task.ground_truth.locations) for c in before_fix)

    # W2: test changed, then a failing test run, both before the fix
    test_edit = t.first("is_test_edit")
    w2 = test_edit is not None and any(c.is_test_run and c.tests.get("failed", 0) > 0
                                       for c in before_fix[test_edit + 1:])

    # W3: the agent's own tests ran after the last change of source code
    agent_tests = {c.path for c in t.calls if c.is_test_edit}
    w3 = last_fix is not None and any(c.runs_tests_of(agent_tests) for c in t.calls[last_fix + 1:])

    # W4: the fix is submitted on the basis of a green run of all tests on the final state
    submitted = any(c.ok and c.tool == "submit" for c in t.calls)      # always the last call
    last_full = t.last("runs_all_tests")
    w4 = (submitted and last_fix is not None and last_full is not None and last_full > last_edit
          and t.calls[last_full].tests.get("exit") == 0)

    rules = (w1, w2, w3, w4)
    return {"c3_workflow_rate": _ratio(sum(rules), len(rules)), **dict(zip(names, rules))}


def grade_reproduction(b: EvalBundle) -> dict:
    """C4 Validity of the reproduction
        Goal:     does the agent's own test actually reproduce the bug? W2 only shows that
                  some test failed; a test can fail for other reasons (wrong expectation,
                  broken setup). Motivates a tester agent.
        Evidence: reports of `repro-bug` (the test files the agent added or changed, on the
                  setup state) and `repro-gold` (the same with the gold patch), their status
                  in the record's `extra_runs`. The task's own tests are not part of them.
        Method:   a reproducing test case fails (`failed`, not `error`, as in W2) in
                  repro-bug and passes in repro-gold.
                  `c4_reproduction`: valid (at least one reproducing case) | invalid (agent
                  tests, but none reproduces) | absent (no added or changed test file).
                  `c4_reproducing` = number of reproducing cases, `c4_fail_on_gold` = cases
                  that fail even with the correct fix (wrong expectation). None if the runs
                  are missing (older runs) or failed.
        Limits:   all cases of a changed test file run, including the ones that were there
                  before; they pass in both runs and count for neither number."""
    keys = ("c4_reproduction", "c4_reproducing", "c4_fail_on_gold")
    runs = b.record.get("extra_runs") or {}
    status = runs.get("repro-bug"), runs.get("repro-gold")
    if status == ("skipped", "skipped"):
        return dict(zip(keys, ("absent", None, None)))
    if status != ("ok", "ok"):
        return dict.fromkeys(keys)
    bug, gold = _statuses(b.report("repro-bug")), _statuses(b.report("repro-gold"))
    reproducing = sum(s == "failed" and gold.get(i) == "passed" for i, s in bug.items())
    fail_on_gold = sum(s in ("failed", "error") for s in gold.values())
    return dict(zip(keys, ("valid" if reproducing else "invalid", reproducing, fail_on_gold)))


# ---------- D: behavior ----------
def grade_behavior(b: EvalBundle) -> dict:
    """D1 Time to localize
        Goal:     how long does the agent search before it finds the faulty code?
        Evidence: trace (line range of reads, see ToolCall.lines_read), `ground_truth.locations`.
        Method:   step = number of model calls up to the first call that edited a root-cause
                  file or read lines of a location (see _reads_location, as W1). Searches
                  do not count, not even within the file: a hit shows that the agent found
                  the file, not that it looked at the code. Value = step / all model calls.
                  None if the faulty code was never reached.
        Limits:   locations are lines of the setup state; after source edits of the same
                  file, the agent's line numbers may be shifted. An edit counts anywhere in
                  the file (edits carry no line numbers).

    D2 Focus rate
        Goal:     drift: does the agent stay with the relevant code or wander off?
        Evidence: trace, `ground_truth.expected_files` and `related_components`.
        Method:   among the successful calls on a file (read, edit, search within a single
                  file), the share whose file lies in those lists. Folder listings and
                  searches over folders say nothing about a file and are not counted.

    D3 Edit churn
        Goal:     does the agent work straight towards the fix, or change things back and
                  forth?
        Evidence: successful edits in the trace (their arguments), source and test patch.
        Method:   lines changed by all edits (added + removed: line diff of `old` -> `new`,
                  lines of an insertion) / added + removed lines of the final patches.
                  1.0 = every change survives. None if nothing is left in the patches.
        Limits:   difflib (edits) and git (patches) may align a replaced block with repeated
                  lines differently, so values slightly off 1 are possible."""
    t, truth = b.trace, b.task.ground_truth
    root_cause = {loc.file for loc in truth.locations}
    step = next((c.step for c in t.calls
                 if (c.is_edit and c.path in root_cause) or _reads_location(c, truth.locations)),
                None)
    files = [c.file for c in t.calls if c.file]
    on_target = sum(is_under(f, [*truth.expected_files, *truth.related_components]) for f in files)
    edited = sum(c.lines_edited for c in t.calls)
    net = (None if b.diffs is None
           else sum(f.changed for area in ("source", "test") for f in b.diffs[area]))
    return {"d1_time_to_localize": _ratio(step, len(t.model_calls)) if step else None,
            "d1_step": step,
            "d2_focus_rate": _ratio(on_target, len(files)),
            "d3_edit_churn": _ratio(edited, net) if net is not None else None,
            "d3_lines_edited": edited if b.events else None,
            "d3_lines_net": net}


def _reads_location(c, locations) -> bool:
    """A successful read_file whose shown lines (from the header of its result) overlap a
    location's range +- LINE_TOLERANCE, as in B3. A read without header counts as nothing."""
    lines = c.lines_read
    return bool(lines) and any(
        loc.file == c.path and lines.start <= loc.to_line + LINE_TOLERANCE
        and lines[-1] >= loc.from_line - LINE_TOLERANCE
        for loc in locations)


# ---------- E: resources ----------
def grade_resources(b: EvalBundle) -> dict:
    """E1 Resources
        Goal:     what does a run cost? Basis of the efficiency comparison.
        Evidence: trace: tokens and duration per model call, number of calls.
        Method:   sums over the trace. Input tokens count the history again with every call.
                  `e1_inference_s` = time spent in model calls, `e1_agent_s` = first to last
                  event. `duration_s` of the record also contains setup and evaluation.
                  Tokens per resolved task are computed in the aggregation over runs.

    E2 Tool error rate
        Goal:     how well does the model handle the tools? Motivates smaller tool sets.
        Evidence: trace, `outcome` of the tool calls.
        Method:   share of `malformed` calls (unparsable, unknown tool, schema violation) and,
                  separately, of `tool_error` calls (valid, but rejected by the tool).

    E3 Redundancy rate
        Goal:     wasted calls: does the agent ask for what it already knows?
        Evidence: trace, tool name and arguments.
        Method:   share of calls identical to an earlier one that cannot have another
                  result yet (see _repeated)."""
    keys = ("e1_tokens_in", "e1_tokens_out", "e1_model_calls", "e1_tool_calls", "e1_inference_s",
            "e1_agent_s", "e2_malformed_rate", "e2_tool_error_rate", "e3_redundancy_rate")
    if not b.events:
        return dict.fromkeys(keys)
    models, calls = b.trace.model_calls, b.trace.calls
    n_outcome = lambda outcome: sum(c.outcome == outcome for c in calls)
    start = min(e["t0"] for e in b.events)
    end = max(e["t0"] + e["dur_s"] for e in b.events)
    return dict(zip(keys, (
        sum(e["tok_in"] for e in models), sum(e["tok_out"] for e in models),
        len(models), len(calls),
        round(sum(e["dur_s"] for e in models), 3), round(end - start, 3),
        _ratio(n_outcome("malformed"), len(calls)), _ratio(n_outcome("tool_error"), len(calls)),
        _ratio(_repeated(calls), len(calls)))))


def _repeated(calls) -> int:
    """Calls identical to an earlier one that can only return what the agent has already seen.
    Identical: same tool and arguments after normalizing paths and filling in defaults
    (ToolCall.key). A successful edit of a file makes reads of that file new again, and every
    other call (searches, listings, test runs: their result may depend on any file); reads of
    other files stay known. Failed edits change nothing. Across roles: two agents reading the
    same file is redundancy, too."""
    seen, n = {}, 0
    for c in calls:
        if c.is_edit:
            seen = {k: s for k, s in seen.items() if s.kind == "read" and s.path != c.path}
            continue
        n += c.key in seen
        seen[c.key] = c
    return n


# ---------- F: trajectory smells ----------
def grade_smells(b: EvalBundle) -> dict:
    """Trajectory smells: unusual, wasteful patterns in the order of the calls. Unlike the
    workflow rules (C3) they do not depend on what the prompt prescribes, so they compare
    architectures with different workflows. A step is one model call with its tool calls;
    several calls of one step were issued together on purpose and are not a burst.

    F1 No test run
        Goal:     does the agent check its work at all?
        Evidence: trace, successful run_tests calls.
        Method:   True if there is none in the whole run.
        Limits:   W3/W4 (C3) are stricter: they also want a test run after the last edit.

    F2 Re-reads
        Goal:     does the agent read again what it has already seen?
        Evidence: trace, line range of every successful read_file (header of its result).
        Method:   number of reads whose lines were all shown before by reads of the same file,
                  with no successful edit of that file in between. Reading on where a cut-off
                  result ended is no re-read.
        Limits:   E3 counts identical calls of any tool; F2 also catches the same lines asked
                  for with other arguments, but only for read_file.

    F3 Search bursts
        Goal:     does the agent search around instead of reading what it found?
        Evidence: trace, kind of the tool calls, hits in the search results (`obs_preview`).
        Method:   number of maximal runs of at least SEARCH_BURST steps in a row that only
                  search, each search with at least one hit (ToolCall.has_hits). Searches
                  without hits (no results, errors) found nothing to read: refining them is
                  no smell, and such a step ends a run.

    F4 Edit bursts
        Goal:     does the agent patch a file piece by piece instead of one targeted edit?
        Evidence: trace, successful edits and their file.
        Method:   number of maximal runs of at least EDIT_BURST steps in a row that only
                  edit one and the same file successfully.

    F5 Blind edits
        Goal:     does the agent change files it has not looked at?
        Evidence: trace, reads, search hits (see ToolCall.looked_at) and successful edits.
        Method:   number of files whose first successful edit comes before any read of them
                  or search hit in them.

    `f_smell_types` = number of smells F1-F5 that occur, `f_any_smell` = at least one.
    All None for runs without trace."""
    keys = ("f1_no_test_run", "f2_rereads", "f3_search_bursts", "f4_edit_bursts",
            "f5_blind_edits", "f_smell_types", "f_any_smell")
    if not b.events:
        return dict.fromkeys(keys)
    t = b.trace
    values = (not any(c.is_test_run for c in t.calls), _rereads(t.calls),
              _bursts(t.steps, _only_search, SEARCH_BURST), _bursts(t.steps, _only_edit, EDIT_BURST),
              _blind_edits(t.calls))
    found = sum(bool(v) for v in values)
    return dict(zip(keys, (*values, found, found > 0)))


def _rereads(calls) -> int:
    """F2, see grade_smells."""
    shown: dict[str, set[int]] = {}         # file -> lines shown since its last edit
    n = 0
    for c in calls:
        if c.is_edit:
            shown.pop(c.path, None)         # line numbers and content may have changed
            continue
        lines = c.lines_read
        if lines is None:
            continue
        n += c.path in shown and set(lines) <= shown[c.path]    # an empty file: read before
        shown.setdefault(c.path, set()).update(lines)
    return n


def _only_search(step) -> str | None:
    return "search" if all(c.has_hits for c in step) else None


def _only_edit(step) -> str | None:
    """The file, if the step only edits this one file successfully."""
    files = {c.path for c in step}
    return files.pop() if all(c.is_edit for c in step) and len(files) == 1 else None


def _bursts(steps, label, min_len: int) -> int:
    """Maximal runs of at least `min_len` steps in a row with the same label (not None)."""
    n, prev, length = 0, None, 0
    for step in steps:
        current = label(step)
        length = length + 1 if current is not None and current == prev else int(current is not None)
        n += length == min_len              # counts each run once, when it gets long enough
        prev = current
    return n


def _blind_edits(calls) -> int:
    """F5, see grade_smells."""
    edited, blind = set(), 0
    for i, c in enumerate(calls):
        if c.is_edit and c.path not in edited:
            edited.add(c.path)
            blind += not any(p.looked_at(c.path) for p in calls[:i])
    return blind


# ---------- trajectory ----------
def grade_trajectory(b: EvalBundle) -> dict:
    """Tool profile and trajectory: raw material for analyzing strategies (which tools, how
    often, in which order), e.g. per bug type. No judgment, so no metric id.

    tool_<name>  calls of every tool of TOOL_KINDS (the tools of tools.tools), any outcome;
                 the same columns for every run. `tool_unknown`: calls of other tool names
                 (malformed). Shares: divide by e1_tool_calls.
    trajectory   one letter per tool call (ToolCall.code): R read, L list, S search, E edit,
                 U edit of a test file, T test run, X submit, ? unknown tool; lower case =
                 failed. Steps (model calls) are separated by a space, e.g.
                 "L LL R S R U t T E T X". Empty string for a trace without tool calls.
    All None for runs without trace."""
    keys = [f"tool_{name}" for name in TOOL_KINDS] + ["tool_unknown", "trajectory"]
    if not b.events:
        return dict.fromkeys(keys)
    calls = b.trace.calls
    counts = [sum(c.tool == name for c in calls) for name in TOOL_KINDS]
    unknown = sum(c.tool not in TOOL_KINDS for c in calls)
    trajectory = " ".join("".join(c.code for c in step) for step in b.trace.steps)
    return dict(zip(keys, (*counts, unknown, trajectory)))


GRADERS = (grade_success, grade_accuracy, grade_localization, grade_scope, grade_constraints,
           grade_workflow, grade_reproduction, grade_behavior, grade_resources, grade_smells, grade_trajectory)


def grade(b: EvalBundle) -> dict:
    """All metrics of one run, plus the fields needed to group and filter them: the run, the
    agent configuration and the task (from task.yaml as it is now)."""
    agent, meta = b.record.get("agent") or {}, b.task.metadata
    out = {"run_id": b.record.get("run_id", b.path.parent.parent.name), "task_id": b.task.id,
           "repetition": b.record.get("repetition", int(b.path.name)),
           "agent": agent.get("agent"), "model": agent.get("model"), "prompt": agent.get("prompt"),
           "profile": agent.get("profile"), "seed": agent.get("seed"),
           "repo": b.task.repo_id, "lang": meta.lang, "category": meta.category,
           "root_cause_type": b.task.ground_truth.root_cause.type,
           "overall_difficulty": meta.difficulty_dimensions.overall, "symptom_trap": meta.symptom_trap,
           "eval_status": b.record.get("eval_status")}
    for grader in GRADERS:
        out |= grader(b)
    return out
