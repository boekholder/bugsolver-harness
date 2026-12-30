from __future__ import annotations
from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from repository.repo_config import RepoConfig


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    def to_markdown(self, level: int = 3, exclude: frozenset[str] | set[str] = frozenset()) -> str:
        lines: list[str] = []
        for name in type(self).model_fields:
            value = getattr(self, name)
            if name in exclude or value is None or value == "" or value == [] or value == {}:
                continue
            lines.append(f"{'#' * level} {name.replace('_', ' ').title()}")
            lines.extend(_render(value, level + 1))
            lines.append("")
        return "\n".join(lines).strip()


def _render(value, level: int) -> list[str]:
    if isinstance(value, _Model):
        return [value.to_markdown(level)]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            if isinstance(item, _Model):
                # nested model in a list: compact "key: value" bullet
                parts = [f"{k}={getattr(item, k)}" for k in type(item).model_fields]
                out.append(f"- {', '.join(parts)}")
            else:
                out.append(f"- {item}")
        return out
    return [str(value)]


Level = Literal["low", "medium", "high"]


class DifficultyDimensions(_Model):
    localization: Level
    observability: Level
    repair: Level
    overall: Level

class TaskMetadata(_Model):
    lang: str
    lang_version: str
    build_tool: str | None = None
    build_tool_version: str | None = None
    framework: str | None = None
    base_commit: str
    title: str
    category: str
    tags: list[str] = []
    difficulty_dimensions: DifficultyDimensions
    symptom_trap: bool | None = None  # a symptom fix exists that leaves the root cause untouched

class TaskProblem(_Model):
    error_desc: str
    reproduction_steps: list[str] = []
    actual_behavior: str
    expected_behavior: str
    constraints: list[str] = []
    evidence: list[str] = []
    hints: list[str] = []

class TaskRootCause(_Model):
    type: str
    description: str

class TaskLocation(_Model):
    file: str
    symbol: str
    from_line: int
    to_line: int

class TaskGroundTruth(_Model):
    description: str
    root_cause: TaskRootCause
    locations: list[TaskLocation]
    related_components: list[str] = []
    expected_files: list[str]
    expected_symbols: list[str] = []

class TaskPatches(_Model):
    setup_patch: Path
    test_patch: Path
    gold_patch: Path

class TaskBudget(_Model):
    max_steps: int
    max_tokens: int
    timeout_s: int
    max_model_calls: int
    max_tool_calls: int
    max_content_tokens: int
    max_retries: int

class TaskEvaluation(_Model):
    fail_to_pass_tests: list[str]
    pass_to_pass_tests: list[str] = []
    test_runner: str

Requirement = Literal["no_new_files", "no_deleted_files", "modify_only", "no_new_dependencies"]


class TaskConstraints(_Model):
    edit_scope: list[str]
    requirements: list[Requirement] = []
    max_changed_src_files: int
    max_changed_src_lines: int

class BenchmarkTask(_Model):
    id: str
    repo_id: str            # set by the loader; the task repo_id YAML entry is merely a reference
    task_dir: Path          # set by loader
    metadata: TaskMetadata
    problem: TaskProblem
    ground_truth: TaskGroundTruth
    patches: TaskPatches
    budget: TaskBudget
    evaluation: TaskEvaluation
    constraints: TaskConstraints

# ---------------- Loader ----------------

def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

def _load_task(task_yaml: Path, repo: RepoConfig) -> BenchmarkTask:
    raw = _read_yaml(task_yaml)
    task_dir = task_yaml.parent
    # Resolve patch paths relative to the task folder
    raw["patches"] = {k: str((task_dir / v).resolve()) for k, v in raw["patches"].items()}
    raw["repo_id"] = repo.id
    raw["task_dir"] = str(task_dir)
    try:
        task = BenchmarkTask(**raw)
    except ValidationError as e:
        raise ValueError(f"Invalid task file {task_yaml}:\n{e}") from e
    for name, p in task.patches.model_dump().items():
        if not p.is_file():
            raise FileNotFoundError(f"{task_yaml}: patches.{name} not found: {p}")
    return task

def load_tasks(repos: dict[str, RepoConfig], project_root: Path,
               only: set[str] | None = None) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []
    for repo in repos.values():
        if not repo.task_registry:
            continue
        registry = (project_root / repo.task_registry).resolve()
        entries = _read_yaml(registry).get("tasks") or []
        for entry in entries:
            task = _load_task((registry.parent / entry).resolve(), repo)
            if only is None or task.id in only:
                tasks.append(task)
    ids = [t.id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate task_ids: {dupes}")
    return tasks