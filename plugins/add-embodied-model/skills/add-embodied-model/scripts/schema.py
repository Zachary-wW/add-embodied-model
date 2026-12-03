from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_SCOPES = ("all", "train", "eval", "data")
VALID_STATUSES = ("pass", "fail", "not_run", "inconclusive", "stale")
DEFAULT_LANDING_DIR = "loongforge/embodied"
DEFAULT_MAX_ROUNDS = 10
DEFAULT_TRUST_MODE = "local"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def normalize_model_slug(model: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", model.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Invalid model name: {model!r}")
    return slug


def is_path_within(candidate: str | Path, parent: str | Path) -> bool:
    cand_real = Path(os.path.realpath(str(candidate)))
    parent_real = Path(os.path.realpath(str(parent)))
    try:
        cand_real.relative_to(parent_real)
        return True
    except ValueError:
        return False


@dataclass
class BaseRepoSnapshot:
    path: str
    realpath: str
    is_git_repo: bool
    head_commit: str | None = None
    dirty_files: list[str] = field(default_factory=list)
    content_fingerprint: str | None = None


@dataclass
class EnvSnapshot:
    role: str
    python_executable: str
    python_realpath: str
    python_version: str | None = None
    sys_prefix: str | None = None
    sys_base_prefix: str | None = None
    cuda_version: str | None = None
    packages: dict[str, str | None] = field(default_factory=dict)
    probe_error: str | None = None


@dataclass
class TaskConfig:
    model: str
    model_slug: str
    base_paths: list[str]
    transplant_path: str
    landing_dir: str
    scope: str
    base_env: str
    target_env: str
    run_root: str
    tokenizer: str | None = None
    ckpt: str | None = None
    datasets: str | None = None
    loss_tol: float | None = None
    max_rounds: int = DEFAULT_MAX_ROUNDS
    trust_mode: str = DEFAULT_TRUST_MODE
    base_repo_snapshots: list[BaseRepoSnapshot] = field(default_factory=list)
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    preparation_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskConfig:
        snapshots = [BaseRepoSnapshot(**item) for item in data.get("base_repo_snapshots", [])]
        payload = dict(data)
        payload["base_repo_snapshots"] = snapshots
        return cls(**payload)


@dataclass
class CheckSpec:
    check_id: str
    enabled: bool
    required: bool
    description: str
    base_cmd: list[str] | None = None
    target_cmd: list[str] | None = None
    expected_base_artifacts: list[str] = field(default_factory=list)
    expected_target_artifacts: list[str] = field(default_factory=list)
    timeout_sec: int = 600
    tolerance_policy: str = "strict"
    loss_tol: float | None = None
    runs_per_side: int = 1
    numerical_mode: str = "deterministic"
    step_origin: int = 1
    num_steps: int = 5
    total_loss_channel: str = "loss"
    subloss_channels: list[str] = field(default_factory=list)
    grad_channels: list[str] = field(default_factory=lambda: ["grad_norm"])
    eval_benchmark: str | None = None
    eval_layer: str = "checkpoint_smoke"


@dataclass
class CheckPlan:
    model: str
    model_slug: str
    scope: str
    tolerance_policy: str
    loss_tol: float | None
    max_rounds: int
    checks: list[CheckSpec] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckPlan:
        checks = [CheckSpec(**item) for item in data.get("checks", [])]
        payload = dict(data)
        payload["checks"] = checks
        return cls(**payload)

    def get_check(self, check_id: str) -> CheckSpec | None:
        for spec in self.checks:
            if spec.check_id == check_id:
                return spec
        return None


@dataclass
class CheckReceipt:
    check_id: str
    attempt: int
    status: str
    exit_code: int
    transplant_fingerprint: str
    base_clean: bool
    dirty_base_paths: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    symptom: dict[str, Any] = field(default_factory=dict)
    hypothesis: str | None = None
    artifacts: dict[str, list[str]] = field(default_factory=dict)
    message: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    binding: dict[str, Any] = field(default_factory=dict)
    repair_round: int | None = None
    trust_mode: str = DEFAULT_TRUST_MODE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckReceipt:
        return cls(**data)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def default_state_dir() -> Path:
    from task_lookup import state_dir

    return state_dir()


def record_active_task(task: TaskConfig) -> list[Path]:
    written: list[Path] = []
    pointer = {
        "run_root": task.run_root,
        "task_json": str(Path(task.run_root) / "task.json"),
        "model": task.model,
        "model_slug": task.model_slug,
        "transplant_path": task.transplant_path,
        "base_paths": task.base_paths,
        "updated_at": utc_now_iso(),
    }

    from task_lookup import private_git_dir

    git_dir = private_git_dir(Path(task.transplant_path))
    if git_dir is not None:
        if any(is_path_within(git_dir, bp) for bp in task.base_paths):
            raise ValueError("refusing to write task pointer into a git-dir inside BASE")
        target_ptr = git_dir / "add-embodied-model-active.json"
        write_json(target_ptr, pointer)
        written.append(target_ptr)

    state_file = default_state_dir() / "active.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file = state_file.with_suffix(".lock")
    with lock_file.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            registry: dict[str, Any] = {"latest": pointer, "by_transplant": {}}
            if state_file.is_file():
                try:
                    existing = read_json(state_file)
                    if isinstance(existing.get("by_transplant"), dict):
                        registry["by_transplant"] = existing["by_transplant"]
                except (OSError, json.JSONDecodeError):
                    pass
            registry["latest"] = pointer
            registry["by_transplant"][os.path.realpath(task.transplant_path)] = pointer
            write_json(state_file, registry)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    written.append(state_file)
    return written
