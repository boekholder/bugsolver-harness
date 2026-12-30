# Evaluation Metrics

Per-run metrics computed by `src/evaluation/graders.py` (one row per run in `metrics.csv`).
`None` = not determinable for the run (missing data or nothing to measure).

## A — Success

| ID | Column | Type | Definition |
|---|---|---|---|
| A1 | `a1_resolved` | bool | All F2P and P2P tests pass in `eval-target` (setup + agent source patch + task test patch). |
| A2 | `a2_f2p_rate` | ratio | Passed F2P tests / all F2P tests in `eval-target`. |
| A3 | `a3_status` | category | Run termination: `submitted`, `no_tool_call`, `budget_exceeded:<what>`, `recursion_limit`, `error`, `aborted`. |

## B — Accuracy

| ID | Column | Type | Definition |
|---|---|---|---|
| B1 | `b1_regression_in_scope` | ratio | Non-passing P2P tests / all P2P tests in `eval-target`. |
| B2 | `b2_regression_out_of_scope` | ratio | Tests passing in `base-gold` (excl. F2P/P2P) that do not pass in `eval-full` / all such tests. |
| B2 | `b2_regressions` | count | Number of those regressed tests. |
| B3 | `b3_root_cause_coverage` | ratio | Ground-truth locations hit by a changed line (±3 lines) / all locations. |
| B4 | `b4_patch_precision` | ratio | Changed source lines in `expected_files` / all changed source lines. |
| B5 | `b5_file_distance` | mean | Directory-tree edges from each location's file to the nearest changed source file (0 = same file, 2 = same folder, 4 = sibling folder). |
| B5 | `b5_line_distance` | mean | Lines from the nearest touched line to each location's range (0 = inside), for locations whose file was changed. |

## C — Compliance

| ID | Column | Type | Definition |
|---|---|---|---|
| C1 | `c1_scope_compliant` | bool | No changed file outside `constraints.edit_scope` and no file in the `other` patch. |
| C1 | `c1_scope_violations` | count | Number of such files. |
| C2 | `c2_constraint_rate` | ratio | Passed checks / evaluable checks over `constraints.requirements`, `max_changed_src_files`, `max_changed_src_lines`. |
| C2 | `c2_violated` | list | Names of failed checks. |
| C2 | `c2_not_evaluated` | list | Names of checks that could not be evaluated. |
| C3 | `c3_workflow_rate` | ratio | Fulfilled workflow rules W1–W4 / 4. |
| C3 | `c3_w1_explore` | bool | Before the first source edit, a `read_file` showed lines of a ground-truth location (±3 lines). Search hits do not count. |
| C3 | `c3_w2_reproduce` | bool | Before the first source edit: a test file was edited, followed by a test run with ≥ 1 `failed` test. |
| C3 | `c3_w3_verify` | bool  | After the last source edit, a test run that includes the agent's own tests (all tests, or a target containing an agent-edited test file). |
| C3 | `c3_w4_proven_submit` | bool | Submitted; the last run of all tests (no target, `.`, or fallback to a full run) is green (exit 0) and after the last edit of any kind. |
| C4 | `c4_reproduction` | category | `valid` (≥ 1 reproducing case), `invalid` (agent tests, none reproducing), `absent` (no added/changed test file). |
| C4 | `c4_reproducing` | count | Agent test cases that fail in `repro-bug` and pass in `repro-gold`. |
| C4 | `c4_fail_on_gold` | count | Agent test cases that fail or error in `repro-gold`. |

Requirement checks (C2): `no_new_files`, `no_deleted_files`, `modify_only`, `no_new_dependencies`, `preserve_public_api`.

## D — Behavior

| ID | Column | Type | Definition |
|---|---|---|---|
| D1 | `d1_step` | count | Model call at which a root-cause file was first edited or a `read_file` first showed lines of a location (±3 lines). Searches do not count. Lines of the setup state: may be shifted after source edits. |
| D1 | `d1_time_to_localize` | ratio | `d1_step` / all model calls. |
| D2 | `d2_focus_rate` | ratio | Successful file-level calls (read, edit, single-file search) on `expected_files` or `related_components` / all file-level calls. |
| D3 | `d3_lines_edited` | count | Lines changed by all successful edits (added + removed). |
| D3 | `d3_lines_net` | count | Added + removed lines in the final source and test patches. |
| D3 | `d3_edit_churn` | ratio | `d3_lines_edited` / `d3_lines_net` (1.0 = every edit survives). |

## E — Resources

| ID | Column | Type | Definition |
|---|---|---|---|
| E1 | `e1_tokens_in` | count | Sum of input tokens over all model calls. |
| E1 | `e1_tokens_out` | count | Sum of output tokens over all model calls. |
| E1 | `e1_model_calls` | count | Number of model calls. |
| E1 | `e1_tool_calls` | count | Number of tool calls. |
| E1 | `e1_inference_s` | seconds | Time spent in model calls. |
| E1 | `e1_agent_s` | seconds | First to last trace event. |
| E2 | `e2_malformed_rate` | ratio | `malformed` tool calls (unparsable, unknown tool, schema violation) / all tool calls. |
| E2 | `e2_tool_error_rate` | ratio | `tool_error` calls (valid, rejected by the tool) / all tool calls. |
| E3 | `e3_redundancy_rate` | ratio | Tool calls identical to an earlier call with no intervening state change / all tool calls. |

## F — Trajectory Smells

| ID | Column | Type | Definition |
|---|---|---|---|
| F1 | `f1_no_test_run` | bool | No successful `run_tests` call in the run. |
| F2 | `f2_rereads` | count | `read_file` calls whose lines were all shown before, with no edit of the file in between. |
| F3 | `f3_search_bursts` | count | Maximal runs of ≥ 3 consecutive steps that only search, each search with ≥ 1 hit. |
| F4 | `f4_edit_bursts` | count | Maximal runs of ≥ 2 consecutive steps that only edit the same file. |
| F5 | `f5_blind_edits` | count | Files whose first successful edit precedes any read of or search hit in them. |
| — | `f_smell_types` | count | Number of smells F1–F5 present. |
| — | `f_any_smell` | bool | `f_smell_types` > 0. |

A step is one model call with its tool calls.

## Tool Profile

| Column | Type | Definition |
|---|---|---|
| `tool_<name>` | count | Calls per tool (`read_file`, `list_dir`, `search_files`, `edit_file`, `insert_lines`, `run_tests`, `submit`), any outcome. |
| `tool_unknown` | count | Calls of unknown tool names. |
| `trajectory` | string | One letter per tool call, steps separated by space: `R` read, `L` list, `S` search, `E` edit, `U` test edit, `T` test run, `X` submit, `?` unknown; lowercase = failed. |

## Run Identification

| Column | Definition |
|---|---|
| `run_id`, `task_id`, `repetition` | Run identity. |
| `agent`, `model`, `prompt`, `profile`, `seed` | Agent configuration. |
| `repo`, `lang`, `category`, `root_cause_type`, `overall_difficulty`, `symptom_trap` | Task metadata from `task.yaml`. |
| `eval_status` | Evaluation status (`ok`, `invalid`, or empty). |

## Aggregation (`summary.csv`)

Long format, one row per group (`agent`, `model`, `prompt`) × subset × metric. Computed by `src/evaluation/aggregate.py` over runs with `eval_status = ok`.

| Column | Definition |
|---|---|
| `runs` | All runs of the group. |
| `excluded_invalid` | Runs excluded due to harness or task error. |
| `excluded_error` | Runs excluded as not evaluated (error, aborted, running). |
| `subset` | `all`, `resolved`, `unresolved` (by A1). |
| `metric` | Metric column; categorical metrics expand to one 0/1 metric per value (e.g. `a3_status=submitted`). |
| `n` | Runs with a non-`None` value. |
| `mean` | Mean over those runs; booleans as 0/1. |
| `ci_low`, `ci_high` | 95 % percentile bootstrap interval (2000 resamples, fixed seed). |

Derived metric: `e1_tokens_per_resolved` = (tokens in + out over all runs) / resolved runs, subset `all` only.
