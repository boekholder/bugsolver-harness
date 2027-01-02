"""Parser for docs/task-catalog.md of order-fulfillment-service.

Reads per task: bug diff, problem description, ground truth, difficulty, symptom trap,
F2P and P2P. Reproduction steps that name the shared request blocks (S1-S10, L1-L3, D1-D2)
are written out; steps this parser cannot expand are reported and must be given in
task_meta.yaml (`reproduction_steps`)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

DASH = "–"          # en dash as used in the catalog ("S1–S10")
PAY = ('`POST /orders/ord-000001/payments` `{"payment_token": "tok_visa"}`, '
       'header `Idempotency-Key: pay-key-1`')


@dataclass
class BugEdit:
    file: str
    old: str
    new: str


@dataclass
class CatalogTask:
    key: str                              # E01, M07, H12
    id: str
    bug: list[BugEdit]
    title: str
    error_desc: str
    given: list[str]                      # expanded where possible
    when: str
    actual_behavior: str
    expected_behavior: str
    root_cause_type: str
    root_cause_description: str           # German, reference only
    locations: list[dict]
    difficulty: dict[str, str]
    symptom_trap: bool
    f2p: list[str]
    p2p: list[str]
    unexpanded: list[str] = field(default_factory=list)


# ---------- generic helpers ----------
def _items(lines: list[str], marker: str) -> list[tuple[int, str]]:
    """Bullet/numbered items with their continuation lines joined: (indent, text)."""
    out: list[tuple[int, str]] = []
    pattern = re.compile(r"^(\s*)(- |\d+\. )(.*)$")
    for line in lines:
        m = pattern.match(line)
        if m and (marker == "any" or m.group(2).strip() == marker):
            out.append((len(m.group(1)), m.group(3).rstrip()))
        elif line.strip() and out:
            indent, text = out[-1]
            out[-1] = (indent, f"{text} {line.strip()}")
    return out


def _split_top(text: str, sep: str) -> list[str]:
    """Split at `sep` outside backticks and braces."""
    parts, depth, tick, cur = [], 0, False, ""
    for ch in text:
        if ch == "`":
            tick = not tick
        elif not tick and ch in "{[":
            depth += 1
        elif not tick and ch in "}]":
            depth -= 1
        if ch == sep and not tick and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def _section(lines: list[str], start: str, stop: tuple[str, ...]) -> list[str]:
    try:
        i = next(n for n, line in enumerate(lines) if line.startswith(start))
    except StopIteration:
        return []
    out = []
    for line in lines[i + 1:]:
        if line.startswith(stop):
            break
        out.append(line)
    return out


def _table(lines: list[str]) -> list[list[str]]:
    rows = [[c.strip() for c in line.strip().strip("|").split("|")]
            for line in lines if line.strip().startswith("|")]
    return [r for r in rows[2:]]       # skip header and separator


def _unquote(s: str) -> str:
    return s.strip().strip("`")


# ---------- blocks ----------
def parse_blocks(text: str) -> dict[str, str]:
    lines = text.splitlines()
    blocks: dict[str, str] = {}
    for name, start in (("S", "  - **S1"), ("L", "  - **L1"), ("D", "  - **D1")):
        i = next(n for n, line in enumerate(lines) if line.startswith(start))
        body = []
        for line in lines[i + 1:]:
            if re.match(r"^  - ", line) or not line.startswith("    "):
                break
            body.append(line)
        for n, (_, item) in enumerate(_items(body, "any"), start=1):
            blocks[f"{name}{n}"] = item
    return blocks


_REF = re.compile(rf"^([SLD])(\d+)(?:{DASH}[SLD]?(\d+))?$")


def _expand_refs(item: str, blocks: dict[str, str]) -> list[str] | None:
    tokens = [t.strip() for t in item.split(",")]
    if not all(_REF.match(t) for t in tokens):
        m = re.match(rf"^(S\d+) \(.*\)$", item)      # "S6 (`STANDARD`: 49.90 EUR)"
        return [blocks[m.group(1)]] if m else None
    out = []
    for t in tokens:
        m = _REF.match(t)
        a = int(m.group(2))
        b = int(m.group(3) or a)
        out += [blocks[f"{m.group(1)}{k}"] for k in range(a, b + 1)]
    return out


def _expand(item: str, blocks: dict[str, str]) -> list[str] | None:
    item = item.strip().rstrip(";").strip()
    if item == "(no prior requests)":
        return []
    if item == "`POST /orders/ord-000001/payments`":
        return [PAY]
    refs = _expand_refs(item, blocks)
    if refs is not None:
        return refs
    if re.search(rf"(^|[ ;,])[SLD]\d+({DASH}|,|;|$| )", item):
        return None                                   # mentions a block in prose
    return [item]


# ---------- tasks ----------
def parse(path: Path) -> list[CatalogTask]:
    text = path.read_text(encoding="utf-8")
    blocks = parse_blocks(text)
    chunks = re.split(r"^### (?=[EMH]\d\d )", text, flags=re.M)[1:]
    return [_task(chunk, blocks) for chunk in chunks]


def _task(chunk: str, blocks: dict[str, str]) -> CatalogTask:
    lines = chunk.splitlines()
    head = re.match(r"([EMH]\d\d) `([^`]+)`", lines[0])
    key, task_id = head.group(1), head.group(2)

    # bug
    diff = re.search(r"\*\*Bug\*\*\s*```diff\n(.*?)```", chunk, flags=re.S).group(1).splitlines()
    file = next(line[6:] for line in diff if line.startswith("--- a/"))
    old, new = [], []
    for line in diff:
        if line.startswith(("---", "+++", "@@")):
            continue
        tag, content = line[:1], line[1:]
        if tag in (" ", ""):
            old.append(content)
            new.append(content)
        elif tag == "-":
            old.append(content)
        elif tag == "+":
            new.append(content)
    bug = [BugEdit(file, "\n".join(old) + "\n", "\n".join(new) + "\n")]

    # problem
    prob = _section(lines, "**Problembeschreibung**", ("**Ground Truth**",))
    top = {}
    for indent, item in _items(prob, "any"):
        m = re.match(r"^`(\w+)`:\s*(.*)$", item)
        if indent == 0 and m:
            top[m.group(1)] = m.group(2)
    repro = _section(prob, "- `reproduction_steps`", ("- `actual_behavior`",))
    given_lines = _section(repro, "  - Given:", ("  - When:",))
    given_head = next(line for line in repro if line.startswith("  - Given:"))[len("  - Given:"):].strip()
    when = " ".join(s.strip() for s in _section(repro, "  - When:", ("  - Given",)))
    when_head = next(line for line in repro if line.startswith("  - When:"))[len("  - When:"):].strip()
    when = f"{when_head} {when}".strip()
    raw_given = []
    if given_head:
        joined = " ".join([given_head, *(s.strip() for s in given_lines)])
        raw_given = _split_top(joined, ";")
    else:
        raw_given = [t for _, t in _items(given_lines, "any")]
    given, unexpanded = [], []
    for item in raw_given:
        exp = _expand(item, blocks)
        if exp is None:
            unexpanded.append(item)
            given.append(item)
        else:
            given += exp

    # ground truth
    gt = _section(lines, "**Ground Truth**", ("**Schwierigkeit**",))
    rc_line = " ".join(t for _, t in _items(gt, "any") if t.startswith("`root_cause`"))
    rc = re.match(r"`root_cause`: `(\w+)`: (.*)", rc_line)
    locations = [{"file": _unquote(r[0]), "symbol": _unquote(r[1].split(" (")[0]),
                  "from_line": int(r[2]), "to_line": int(r[3])} for r in _table(gt)]

    # difficulty
    diff_rows = _table(_section(lines, "**Schwierigkeit**", ("`symptom_trap",)))
    difficulty = {r[0]: r[3].strip("*") for r in diff_rows}
    trap = re.search(r"`symptom_trap: (true|false)`", chunk).group(1) == "true"

    def ids(section: list[str]) -> list[str]:
        out = []
        for _, item in _items(section, "-"):
            m = re.search(r"`(tests/[^`]+)`", item)
            if m:
                out.append(m.group(1))
        return out

    f2p = ids(_section(lines, "**F2P**", ("**P2P**",)))
    p2p = ids(_section(lines, "**P2P**", ("---",)))
    return CatalogTask(key, task_id, bug, top["title"], top["error_desc"], given, when,
                       top["actual_behavior"], top["expected_behavior"], rc.group(1), rc.group(2),
                       locations, difficulty, trap, f2p, p2p, unexpanded)


if __name__ == "__main__":
    import sys
    for t in parse(Path(sys.argv[1])):
        print(f"{t.key} {t.id}: {len(t.given)} given, {len(t.f2p)} F2P, {len(t.p2p)} P2P, "
              f"{t.difficulty}, trap={t.symptom_trap}, locs={[(l['symbol'], l['from_line']) for l in t.locations]}")
        for u in t.unexpanded:
            print("   UNEXPANDED:", u[:150])
