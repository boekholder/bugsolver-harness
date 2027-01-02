"""Builds the order-fulfillment-service benchmark tasks from the task catalog.

    python build_tasks.py [--only E01 M03 ...] [--jobs 4] [--keep]

Sources: order-fulfillment-service/docs/task-catalog.md (bug, problem, ground truth, difficulty,
F2P, P2P) and task_meta.yaml (category, root cause type, English descriptions, tags, related
components, reproduction steps the parser cannot expand).

Per task, in a git worktree of the base commit (LF line endings, like the Docker workspace):
  1. insert the bug, run the whole suite: the red tests must be exactly the F2P tests, the
     P2P tests must pass
  2. remove the F2P tests (whole functions, or single parametrize cases), then helpers that
     only the removed tests used, unused imports; ruff format the touched test files
  3. run the whole suite again: it must be green (setup state); replay the reproduction steps
     against the API with the bug and on base (replay.py): the When request must answer as
     actual_behavior and expected_behavior say
  4. export setup.patch (base -> setup), gold.patch (setup -> base, src) and test.patch
     (setup -> base, tests); locations are taken from the gold patch in setup-state lines
  5. write tasks/<nnn>/task.yaml and the task registry
The harness check (src/validate_tasks.py, Docker) runs afterwards as usual."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

import catalog as cat

HERE = Path(__file__).resolve().parent
TASKS = HERE.parent / "tasks"
OFS = HERE.parents[3] / "order-fulfillment-service"
CATALOG = OFS / "docs" / "task-catalog.md"
BASE = "98a6cdfca3ef38ced4f6697e59775fd84749c856"
PKG = "src/order_fulfillment/"
_BIN = OFS / ".venv" / ("Scripts" if os.name == "nt" else "bin")
PY = _BIN / ("python.exe" if os.name == "nt" else "python")
RUFF = _BIN / ("ruff.exe" if os.name == "nt" else "ruff")
START = "2026-03-02T09:30:00Z"   # the clock of every reproduction until a step moves it
WORK = Path(os.environ.get("OFS_BUILD_DIR", tempfile.gettempdir())) / "ofs-task-build"

REQUIREMENTS = ["modify_only", "no_new_dependencies", "no_new_files", "no_deleted_files"]
BUDGETS = {   # abort limits only, by overall difficulty
    "low": {"max_steps": 60, "max_tokens": 2_000_000, "timeout_s": 1800, "max_model_calls": 80,
            "max_tool_calls": 150, "max_content_tokens": 16384, "max_retries": 3},
    "medium": {"max_steps": 90, "max_tokens": 3_000_000, "timeout_s": 3600, "max_model_calls": 120,
               "max_tool_calls": 225, "max_content_tokens": 16384, "max_retries": 3},
    "high": {"max_steps": 120, "max_tokens": 4_000_000, "timeout_s": 5400, "max_model_calls": 160,
             "max_tool_calls": 300, "max_content_tokens": 16384, "max_retries": 3},
}
CATEGORIES = {"validation", "calculation", "selection", "state_management", "date_time", "event_integration"}
ROOT_CAUSE_TYPES = {"incorrect_condition", "missing_code", "wrong_reference", "incorrect_computation",
                    "incorrect_control_flow"}
_GIT_LOCK = threading.Lock()


class BuildError(Exception):
    pass


# ---------- process helpers ----------
def run(cmd: list, cwd: Path, env: dict | None = None, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if check and proc.returncode != 0:
        raise BuildError(f"{' '.join(map(str, cmd))} failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return proc


def git(cwd: Path, *args: str, check: bool = True) -> str:
    return run(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", *args], cwd, check=check).stdout


def make_worktree(path: Path) -> None:
    with _GIT_LOCK:
        if path.exists():
            git(OFS, "worktree", "remove", "--force", str(path), check=False)
            shutil.rmtree(path, ignore_errors=True)
        git(OFS, "worktree", "prune")
        git(OFS, "worktree", "add", "--detach", "--force", str(path), BASE)


def drop_worktree(path: Path) -> None:
    with _GIT_LOCK:
        git(OFS, "worktree", "remove", "--force", str(path), check=False)
        shutil.rmtree(path, ignore_errors=True)


def pytest(wt: Path, name: str) -> dict:
    report = wt.parent / f"{wt.name}.{name}.json"
    report.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(wt / "src"), str(HERE)]),
           "OFS_REPORT": str(report), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("VIRTUAL_ENV", None)
    proc = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "ofs_pytest_plugin", "tests"],
               wt, env=env, check=False)
    if not report.is_file():
        raise BuildError(f"pytest ({name}) wrote no report:\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    data = json.loads(report.read_text(encoding="utf-8"))
    package = Path(data.get("package") or "")
    if wt.resolve() not in package.resolve().parents:
        raise BuildError(f"pytest ({name}) imported order_fulfillment from {package}, not from the worktree")
    data["tail"] = proc.stdout[-2000:]
    return data


def failed(report: dict) -> set[str]:
    return {n for n, s in report["results"].items() if s == "failed"}


# ---------- source surgery ----------
def _read(path: Path) -> bytes:
    return path.read_bytes()


def _line_starts(src: bytes) -> list[int]:
    starts = [0]
    for i, b in enumerate(src):
        if b == 0x0A:
            starts.append(i + 1)
    return starts


def _find(tree: ast.Module, names: tuple[str, ...]) -> ast.AST:
    body, node = tree.body, None
    for name in names:
        hits = [n for n in body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name]
        if len(hits) != 1:
            raise BuildError(f"expected one definition of {'.'.join(names)}, found {len(hits)}")
        node = hits[0]
        body = node.body
    return node


def _def_span(node: ast.AST, lines: list[bytes], starts: list[int]) -> tuple[int, int]:
    """Byte span of a definition with its decorators and the comment lines directly above it."""
    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    while first > 1 and lines[first - 2].strip().startswith(b"#"):
        first -= 1
    end = node.end_lineno
    return starts[first - 1], starts[end] if end < len(starts) else sum(map(len, lines))


def _is_parametrize(dec: ast.expr) -> bool:
    return isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "parametrize"


def _merge(spans: list[tuple[int, int, bytes]]) -> list[tuple[int, int, bytes]]:
    out: list[tuple[int, int, bytes]] = []
    for s, e, r in sorted(spans):
        if out and s < out[-1][1]:
            if r or out[-1][2]:
                raise BuildError("overlapping edits")
            out[-1] = (out[-1][0], max(e, out[-1][1]), b"")
        else:
            out.append((s, e, r))
    return out


def _apply(src: bytes, spans: list[tuple[int, int, bytes]]) -> bytes:
    for s, e, r in sorted(_merge(spans), reverse=True):
        src = src[:s] + r + src[e:]
    return src


def remove_tests(wt: Path, f2p: list[str], collected: dict, log: list[str]) -> set[str]:
    """Removes the F2P tests from the test files; returns the touched files."""
    groups: dict[tuple[str, tuple[str, ...], str], set[str]] = {}
    for nid in f2p:
        if nid not in collected:
            raise BuildError(f"F2P test not collected: {nid}")
        path, *rest = nid.split("::")
        groups.setdefault((path, tuple(rest[:-1]), collected[nid]["function"]), set()).add(nid)

    by_file: dict[str, list[tuple[tuple[str, ...], str, set[str]]]] = {}
    for (path, classes, func), ids in groups.items():
        by_file.setdefault(path, []).append((classes, func, ids))

    for path, entries in by_file.items():
        file = wt / path
        src = _read(file)
        tree = ast.parse(src)
        lines, starts = src.splitlines(keepends=True), _line_starts(src)
        spans: list[tuple[int, int, bytes]] = []
        removed_funcs: dict[tuple[str, ...], set[str]] = {}
        for classes, func, ids in entries:
            siblings = {n for n in collected if n.split("::")[0] == path
                        and tuple(n.split("::")[1:-1]) == classes and collected[n]["function"] == func}
            node = _find(tree, (*classes, func))
            if ids == siblings:
                spans.append((*_def_span(node, lines, starts), b""))
                removed_funcs.setdefault(classes, set()).add(func)
                log.append(f"removed {path}::{'::'.join((*classes, func))}")
                continue
            decorators = [d for d in node.decorator_list if _is_parametrize(d)]
            if len(decorators) != 1:
                raise BuildError(f"{path}::{func}: cannot remove single cases with {len(decorators)} parametrize marks")
            call = decorators[0]
            values = call.args[1] if len(call.args) > 1 else next(k.value for k in call.keywords if k.arg == "argvalues")
            if not isinstance(values, (ast.List, ast.Tuple)):
                raise BuildError(f"{path}::{func}: parametrize values are not a literal list")
            indices = set()
            for nid in ids:
                found = set(collected[nid]["indices"].values())
                if len(found) != 1:
                    raise BuildError(f"{nid}: unexpected parametrize indices {found}")
                indices |= found
            elts = values.elts
            pos = lambda ln, col: starts[ln - 1] + col
            kept = [i for i in range(len(elts)) if i not in indices]
            for i in sorted(indices):
                if i + 1 < len(elts):
                    spans.append((pos(elts[i].lineno, elts[i].col_offset),
                                  pos(elts[i + 1].lineno, elts[i + 1].col_offset), b""))
                else:
                    last_kept = max(k for k in kept if k < i)
                    spans.append((pos(elts[last_kept].end_lineno, elts[last_kept].end_col_offset),
                                  pos(elts[i].end_lineno, elts[i].end_col_offset), b""))
            log.append(f"removed cases {sorted(i for i in indices)} of {path}::{'::'.join((*classes, func))}")
        # a class left without tests goes as a whole
        for classes, funcs in removed_funcs.items():
            if not classes:
                continue
            cls = _find(tree, classes)
            left = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    and n.name not in funcs and n.name.startswith(("test", "Test"))]
            if not left:
                spans.append((*_def_span(cls, lines, starts), b""))
                log.append(f"removed empty class {path}::{'::'.join(classes)}")
        file.write_bytes(_apply(src, spans))
    return set(by_file)


_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _module_names(tree: ast.Module) -> dict[str, ast.AST]:
    out: dict[str, ast.AST] = {}
    for n in tree.body:
        if isinstance(n, _DEF_TYPES):
            out[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name):
                out[targets[0].id] = n
    return {k: v for k, v in out.items() if not k.startswith(("test", "Test")) and not k.startswith("__")}


def usage_counts(wt: Path) -> dict[tuple[str, str], int]:
    """(file, name) -> occurrences of a module-level name of the test files, over all test files."""
    files = {p: p.read_text(encoding="utf-8") for p in (wt / "tests").rglob("*.py")}
    text = "\n".join(files.values())
    out = {}
    for p, src in files.items():
        for name in _module_names(ast.parse(src)):
            out[(p.relative_to(wt).as_posix(), name)] = len(re.findall(rf"\b{re.escape(name)}\b", text)) - 1
    return out


def remove_orphans(wt: Path, before: dict[tuple[str, str], int], log: list[str]) -> set[str]:
    """Removes module-level helpers of the test files that were used before and no longer are."""
    touched: set[str] = set()
    while True:
        now = usage_counts(wt)
        orphans = [k for k, n in now.items() if n <= 0 and before.get(k, 0) > 0]
        if not orphans:
            return touched
        for path in {p for p, _ in orphans}:
            file = wt / path
            src = _read(file)
            tree = ast.parse(src)
            lines, starts = src.splitlines(keepends=True), _line_starts(src)
            names = _module_names(tree)
            spans = [(*_def_span(names[n], lines, starts), b"") for p, n in orphans if p == path]
            file.write_bytes(_apply(src, spans))
            touched.add(path)
            log += [f"removed helper {p}::{n} (no longer used)" for p, n in orphans if p == path]


def apply_bug(wt: Path, edits: list[cat.BugEdit]) -> None:
    for e in edits:
        file = wt / e.file
        text = file.read_bytes().decode("utf-8")
        if "\r" in text:
            raise BuildError(f"{e.file}: CRLF in worktree")
        n = text.count(e.old)
        if n != 1:
            raise BuildError(f"{e.file}: bug text found {n} times:\n{e.old}")
        file.write_bytes(text.replace(e.old, e.new).encode("utf-8"))


# ---------- patches and locations ----------
def diff(wt: Path, a: str, b: str, *paths: str) -> str:
    return git(wt, "diff", "--no-color", "--no-ext-diff", "--no-renames", a, b, "--", *paths)


def patch_files(patch: str) -> list[str]:
    return re.findall(r"^diff --git a/(\S+) b/", patch, flags=re.M)


def changed_blocks(patch: str) -> dict[str, list[tuple[int, int]]]:
    """Per file, the setup-side line ranges of each block of changes (the patch goes from the
    setup state to the base). A pure insertion counts as its two neighbouring lines."""
    out: dict[str, list[tuple[int, int]]] = {}
    file = None
    old = 0
    block: list[int] = []
    insert_at: int | None = None

    def close():
        nonlocal block, insert_at
        if file is not None and (block or insert_at is not None):
            lo, hi = (min(block), max(block)) if block else (insert_at - 1, insert_at)
            out.setdefault(file, []).append((max(lo, 1), hi))
        block, insert_at = [], None

    for line in patch.splitlines():
        if line.startswith("diff --git"):
            close()
            file = None
        elif line.startswith("--- "):
            file = line[6:] if line.startswith("--- a/") else None
        elif line.startswith("+++ "):
            continue
        elif line.startswith("@@"):
            close()
            old = int(re.match(r"@@ -(\d+)", line).group(1))
        elif line.startswith("-"):
            block.append(old)
            old += 1
        elif line.startswith("+"):
            if not block and insert_at is None:
                insert_at = old
        elif line.startswith(" "):
            close()
            old += 1
    close()
    return out


def changed_line_count(patch: str) -> int:
    return sum(1 for line in patch.splitlines()
               if line[:1] in "+-" and not line.startswith(("+++ ", "--- ")))


def symbol_range(file: Path, symbol: str) -> tuple[int, int]:
    node = _find(ast.parse(file.read_bytes()), tuple(symbol.split(".")))
    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    return first, node.end_lineno


# ---------- task.yaml ----------
class _Dumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)


def _dump(data: dict) -> str:
    text = yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120,
                     default_flow_style=False)
    out = []
    for i, line in enumerate(text.splitlines()):
        if i and re.match(r"^[a-z_]+:", line) and not re.match(r"^(repo_id):", line):
            out.append("")
        out.append(line)
    return "# yaml-language-server: $schema=../../../task.schema.json\n" + "\n".join(out) + "\n"


def expand_override(item, blocks: dict[str, str]) -> list[str]:
    if isinstance(item, str):
        return [" ".join(item.split())]
    refs = cat._expand_refs(item["blocks"].replace("-", cat.DASH), blocks)
    if refs is None:
        raise BuildError(f"unknown blocks {item['blocks']}")
    out = []
    for text in refs:
        for old, new in (item.get("replace") or {}).items():
            if old not in text:
                raise BuildError(f"override: {old!r} not in {text!r}")
            text = text.replace(old, new)
        out.append(f"{item.get('prefix', '')}{text}{item.get('suffix', '')}")
    return out


def reproduction_steps(t: cat.CatalogTask, meta: dict, blocks: dict[str, str]) -> list[str]:
    overrides = meta.get("given_override") or []
    used = set()
    given: list[str] = []
    for step in t.given:
        hit = [i for i, o in enumerate(overrides) if o["match"] in step]
        if len(hit) > 1:
            raise BuildError(f"several overrides match {step!r}")
        if hit:
            used.add(hit[0])
            for item in overrides[hit[0]]["with"]:
                given += expand_override(item, blocks)
        elif step in t.unexpanded:
            raise BuildError(f"step needs an override in task_meta.yaml: {step!r}")
        else:
            given.append(step)
    if unused := set(range(len(overrides))) - used:
        raise BuildError(f"overrides match no step: {[overrides[i]['match'] for i in unused]}")
    start = " ".join((meta.get("start") or "a fresh instance of the service with an empty database").split())
    return ([f"Given {start}; the clock reads {START} and only moves where a step says \"at …\""]
            + [f"And {_lower_first(g)}" for g in given] + [f"When {_lower_first(t.when)}"])


def _lower_first(text: str) -> str:
    return text[0].lower() + text[1:] if text[:1].isalpha() else text


# ---------- replay of the reproduction steps ----------
_CODE = re.compile(r"`(\d{3})`")
_AMOUNT = re.compile(r"(?<![\d.])\d+\.\d{2}(?![\d])")


def replay(wt: Path, steps: list[str], name: str) -> list[dict]:
    """Runs the steps against the API of the worktree (replay.py) and returns one entry per request."""
    src, out = wt.parent / f"{wt.name}.{name}.steps.json", wt.parent / f"{wt.name}.{name}.replay.json"
    src.write_text(json.dumps(steps, ensure_ascii=False), encoding="utf-8")
    out.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": str(wt / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    env.pop("VIRTUAL_ENV", None)
    proc = run([PY, HERE / "replay.py", src, out], wt, env=env, check=False)
    if not out.is_file():
        raise BuildError(f"replay ({name}) wrote nothing:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    data = json.loads(out.read_text(encoding="utf-8"))
    if wt.resolve() not in Path(data["package"]).resolve().parents:
        raise BuildError(f"replay ({name}) imported order_fulfillment from {data['package']}")
    if "error" in data:
        raise BuildError(f"replay ({name}): {data['error']}")
    return data["steps"]


def _tokens(text: str) -> set[str]:
    """Values a behaviour text names: amounts and backticked values (JSON in canonical form), no requests."""
    found = set(_AMOUNT.findall(text))
    for tok in re.findall(r"`([^`]+)`", text):
        if re.match(r"^(GET|POST|PUT|PATCH|DELETE) ", tok) or re.fullmatch(r"\d{3}", tok):
            continue
        if tok[:1] in "{[":
            try:
                tok = json.dumps(json.loads(tok), ensure_ascii=False)
            except ValueError:
                pass
        found.add(tok)
    return found


def _text(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def check_replay(t: cat.CatalogTask, bug: list[dict], base: list[dict], res: Result) -> None:
    """Hard: every Given request answers 2xx or the status its note names, in both states; the When request
    answers the status of actual_behavior with the bug and of expected_behavior on base, and the two answers
    differ. Soft (warnings): the values the texts name show up in the answers."""
    for state, steps in (("bug", bug), ("base", base)):
        for s in steps[:-1]:
            want = _CODE.search(s["note"])
            ok = s["status"] == int(want[1]) if want else 200 <= s["status"] < 300
            if not ok:
                raise BuildError(f"replay ({state}): {s['step']!r} answered {s['status']} "
                                 f"{_text(s['response'])[:400]}")
        if not steps[-1]["when"]:
            raise BuildError(f"replay ({state}): the last step is not the When step")
    for state, when, text in (("bug", bug[-1], t.actual_behavior), ("base", base[-1], t.expected_behavior)):
        want = _CODE.search(text)
        if not want:
            raise BuildError(f"no status code in the {state} behaviour: {text!r}")
        if when["status"] != int(want[1]):
            raise BuildError(f"replay ({state}): When answered {when['status']}, the text says {want[1]}: "
                             f"{_text(when['response'])[:600]}")
    if bug[-1]["status"] == base[-1]["status"] and bug[-1]["response"] == base[-1]["response"]:
        raise BuildError("replay: the When request answers the same with and without the bug")
    for state, steps, text in (("bug", bug, t.actual_behavior), ("base", base, t.expected_behavior)):
        when, everything = _text(steps[-1]["response"]), _text([s["response"] for s in steps])
        if missing := sorted(tok for tok in _tokens(text) if tok not in when and tok not in everything):
            res.warnings.append(f"replay ({state}): named in the behaviour but in no answer: {missing}")
        for s in steps[:-1]:
            if s["note"] and (gone := sorted(tok for tok in _tokens(s["note"]) if tok not in _text(s["response"]))):
                res.warnings.append(f"replay ({state}): {s['step'][:80]!r} answer lacks {gone}")
    res.log.append(f"replay: {len(bug)} requests, When {bug[-1]['status']} with the bug, {base[-1]['status']} on base")


# ---------- one task ----------
@dataclass
class Result:
    key: str
    number: str
    ok: bool = False
    log: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def build(t: cat.CatalogTask, meta: dict, blocks: dict[str, str], base_report: dict, base_wt: Path,
          keep: bool) -> Result:
    res = Result(t.key, meta["number"])
    wt = WORK / f"{meta['number']}-{t.key}"
    try:
        if meta["category"] not in CATEGORIES or meta["root_cause_type"] not in ROOT_CAUSE_TYPES:
            raise BuildError(f"unknown category or root cause type: {meta['category']}, {meta['root_cause_type']}")
        steps = reproduction_steps(t, meta, blocks)
        make_worktree(wt)

        # 1. bug with the full suite
        apply_bug(wt, t.bug)
        bug = pytest(wt, "bug")
        red, f2p = failed(bug), set(t.f2p)
        if missing := f2p - set(bug["collected"]):
            raise BuildError(f"F2P not collected: {sorted(missing)}")
        if red != f2p:
            raise BuildError(f"red tests differ from F2P\n  red, not F2P: {sorted(red - f2p)}\n"
                             f"  F2P, not red: {sorted(f2p - red)}")
        if bad := [n for n in t.p2p if bug["results"].get(n) != "passed" or base_report["results"].get(n) != "passed"]:
            raise BuildError(f"P2P not passing on base and with the bug: {bad}")
        if bad := [n for n in t.f2p if base_report["results"].get(n) != "passed"]:
            raise BuildError(f"F2P not passing on base: {bad}")
        res.log.append(f"bug: {len(red)} red = F2P, {len(bug['collected'])} collected")

        # 2. remove the F2P tests; cases that cannot be cut out are defused by hand (task_meta.yaml)
        before = usage_counts(wt)
        handled: set[str] = set()
        touched: set[str] = set()
        for edit in meta.get("test_edits") or []:
            apply_bug(wt, [cat.BugEdit(edit["file"], edit["old"], edit["new"])])
            handled |= set(edit["handles"])
            touched.add(edit["file"])
            res.log.append(f"defused {', '.join(edit['handles'])} by hand")
        if extra := handled - f2p:
            raise BuildError(f"test_edits handle tests that are not F2P: {sorted(extra)}")
        touched |= remove_tests(wt, [n for n in t.f2p if n not in handled], bug["collected"], res.log)
        touched |= remove_orphans(wt, before, res.log)
        files = sorted(touched)
        run([RUFF, "check", "--select", "F401,I001", "--fix", "--quiet", *files], wt, check=False)
        run([RUFF, "format", "--quiet", *files], wt)
        lint = run([RUFF, "check", "--quiet", *files], wt, check=False)
        if lint.returncode:
            res.warnings.append(f"ruff on the setup tests:\n{lint.stdout.strip()}")

        # 3. setup state
        setup = pytest(wt, "setup")
        if setup["exitstatus"] != 0 or failed(setup):
            raise BuildError(f"setup state not green: {sorted(failed(setup))}\n{setup['tail']}")
        if still := (f2p - handled) & set(setup["collected"]):
            raise BuildError(f"F2P still present in setup state: {sorted(still)}")
        res.log.append(f"setup: {len(setup['collected'])} tests green "
                       f"({len(bug['collected']) - len(setup['collected'])} removed)")
        check_replay(t, replay(wt, steps, "bug"), replay(base_wt, steps, f"base-{meta['number']}"), res)

        # 4. patches
        git(wt, "add", "-A")
        git(wt, "-c", "user.name=task-builder", "-c", "user.email=task-builder@localhost",
            "commit", "-q", "--no-verify", "-m", "setup")
        setup_patch = diff(wt, BASE, "HEAD")
        gold_patch = diff(wt, "HEAD", BASE, "src")
        test_patch = diff(wt, "HEAD", BASE, "tests")
        if other := [f for f in patch_files(setup_patch) if not f.startswith(("src/", "tests/"))]:
            raise BuildError(f"setup patch touches {other}")
        gold_files, test_files = patch_files(gold_patch), patch_files(test_patch)

        blocks_by_file = changed_blocks(gold_patch)
        locations = []
        for loc in t.locations:
            lo_sym, hi_sym = symbol_range(wt / loc["file"], loc["symbol"])
            if loc["file"] in blocks_by_file:
                ranges = blocks_by_file[loc["file"]]
                lo, hi = min(r[0] for r in ranges), max(r[1] for r in ranges)
            else:
                lo, hi = loc["from_line"], loc["to_line"]
                res.log.append(f"location {loc['file']}:{lo}-{hi} is not in the gold patch (other legitimate fix)")
            if not (lo_sym <= lo <= hi <= hi_sym):
                raise BuildError(f"location {loc['file']}:{lo}-{hi} outside {loc['symbol']} ({lo_sym}-{hi_sym})")
            if (lo, hi) != (loc["from_line"], loc["to_line"]):
                res.log.append(f"location {loc['symbol']}: setup lines {lo}-{hi}, catalog (base) "
                               f"{loc['from_line']}-{loc['to_line']}")
            locations.append({"file": loc["file"], "symbol": loc["symbol"], "from_line": lo, "to_line": hi})
        if uncovered := set(gold_files) - {l["file"] for l in locations}:
            raise BuildError(f"gold patch changes files without location: {uncovered}")

        loc_files = list(dict.fromkeys(l["file"] for l in locations))
        scope = [*loc_files, *sorted(test_files)]
        related = []
        for r in meta["related_components"]:
            path = PKG + r
            if not (wt / path).exists():
                raise BuildError(f"related component does not exist: {path}")
            if path not in scope:
                related.append(path)
        gold_lines = changed_line_count(gold_patch)

        task = {
            "id": t.id,
            "repo_id": "order-fulfillment-service",
            "metadata": {
                "lang": "python", "lang_version": "3.14", "build_tool": "", "build_tool_version": "",
                "framework": "fastapi", "base_commit": BASE, "title": t.title, "category": meta["category"],
                "tags": meta["tags"], "difficulty_dimensions": t.difficulty, "symptom_trap": t.symptom_trap,
            },
            "problem": {
                "error_desc": t.error_desc, "reproduction_steps": steps, "actual_behavior": t.actual_behavior,
                "expected_behavior": t.expected_behavior, "constraints": [], "evidence": [],
            },
            "ground_truth": {
                "description": " ".join(meta["description"].split()),
                "root_cause": {"type": meta["root_cause_type"], "description": " ".join(meta["root_cause"].split())},
                "locations": locations,
                "related_components": related,
                "expected_files": scope,
                "expected_symbols": list(dict.fromkeys(l["symbol"] for l in locations)),
            },
            "patches": {"setup_patch": "./setup.patch", "test_patch": "./test.patch", "gold_patch": "./gold.patch"},
            "budget": BUDGETS[t.difficulty["overall"]],
            "evaluation": {"fail_to_pass_tests": t.f2p, "pass_to_pass_tests": t.p2p, "test_runner": "unit-all"},
            "constraints": {
                "edit_scope": list(scope), "requirements": list(REQUIREMENTS),
                "max_changed_src_files": len(gold_files), "max_changed_src_lines": max(10, 3 * gold_lines),
            },
        }
        out = TASKS / meta["number"]
        out.mkdir(parents=True, exist_ok=True)
        for name, patch in (("setup.patch", setup_patch), ("test.patch", test_patch), ("gold.patch", gold_patch)):
            (out / name).write_bytes(patch.encode("utf-8"))
        (out / "task.yaml").write_bytes(_dump(task).encode("utf-8"))
        res.log.append(f"written: {out} (gold {gold_lines} lines in {len(gold_files)} file(s), "
                       f"test patch {len(test_files)} file(s))")
        res.ok = True
    except BuildError as e:
        res.error = str(e)
    finally:
        if not keep:
            drop_worktree(wt)
    return res


def write_registry() -> None:
    entries = sorted(p.parent.name for p in TASKS.glob("*/task.yaml"))
    text = "tasks:\n" + "".join(f"  - {e}/task.yaml\n" for e in entries)
    (TASKS / "task_registry.yaml").write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", help="catalog keys (E01) or task numbers (001)")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--keep", action="store_true", help="keep the worktrees")
    args = parser.parse_args(argv)

    tasks = cat.parse(CATALOG)
    blocks = cat.parse_blocks(CATALOG.read_text(encoding="utf-8"))
    meta = yaml.safe_load((HERE / "task_meta.yaml").read_text(encoding="utf-8"))["tasks"]
    if missing := {t.key for t in tasks} - set(meta):
        raise SystemExit(f"task_meta.yaml lacks {sorted(missing)}")
    numbers = [m["number"] for m in meta.values()]
    if len(set(numbers)) != len(numbers):
        raise SystemExit("task numbers are not unique")
    if args.only:
        tasks = [t for t in tasks if t.key in args.only or meta[t.key]["number"] in args.only]

    WORK.mkdir(parents=True, exist_ok=True)
    base_wt = WORK / "base"
    make_worktree(base_wt)
    try:
        base_report = pytest(base_wt, "base")
        if failed(base_report) or base_report["exitstatus"] != 0:
            raise SystemExit(f"base suite is not green: {sorted(failed(base_report))}")
        print(f"base {BASE[:7]}: {len(base_report['collected'])} tests green", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(lambda t: build(t, meta[t.key], blocks, base_report, base_wt, args.keep), tasks))
    finally:
        if not args.keep:
            drop_worktree(base_wt)
    write_registry()
    for r in results:
        print(f"\n{r.number} {r.key}: {'ok' if r.ok else 'FAILED'}")
        for line in r.log:
            print(f"  {line}")
        for w in r.warnings:
            print(f"  warning: {w}")
        if r.error:
            print(f"  error: {r.error}")
    print(f"\n{sum(r.ok for r in results)}/{len(results)} tasks built")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
