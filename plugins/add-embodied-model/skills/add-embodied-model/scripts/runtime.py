from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_SCOPES = ("all", "train", "eval", "data")
DEFAULT_LANDING_DIR = "loongforge/embodied"
DEFAULT_MAX_ROUNDS = 10
DEFAULT_TRUST_MODE = "local"
POINTER_NAME = "add-embodied-model-active.json"

TRACKED_PACKAGES = (
    "torch",
    "jax",
    "transformers",
    "lerobot",
    "flash-attn",
    "deepspeed",
    "accelerate",
    "numpy",
    "tensorboard",
)

_IGNORED_PARTS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache"})
_IGNORED_SUFFIXES = (".pyc", ".pyo")
_EPHEMERAL_ENV_KEYS = frozenset({"PYTHONPATH", "PYTHONHOME", "PWD", "OLDPWD", "SHLVL", "_"})

_ENV_PROBE_CODE = """
import importlib.metadata as md, json, sys
pkgs = ["torch", "jax", "transformers", "lerobot", "flash-attn", "deepspeed", "accelerate", "numpy", "tensorboard"]
versions = {}
for name in pkgs:
    try:
        versions[name] = md.version(name)
    except md.PackageNotFoundError:
        versions[name] = None
cuda_ver = None
for dist in ("nvidia-cuda-runtime-cu12", "nvidia-cuda-runtime-cu11"):
    try:
        cuda_ver = md.version(dist)
        break
    except md.PackageNotFoundError:
        continue
if cuda_ver is None and versions.get("torch") and "+cu" in versions["torch"]:
    cuda_ver = versions["torch"].split("+cu", 1)[1]
print(json.dumps({
    "python_version": ".".join(map(str, sys.version_info[:3])),
    "sys_prefix": sys.prefix,
    "sys_base_prefix": getattr(sys, "base_prefix", sys.prefix),
    "cuda_version": cuda_ver,
    "packages": versions,
}))
""".strip()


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


def safe_artifact(root: Path, relative: str, anchor: Path | None = None) -> Path:
    base = anchor if anchor is not None else root
    if root.is_symlink() or not is_path_within(root, base):
        raise ValueError(f"artifact root escaped anchor: {root}")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts or not is_path_within(root / rel, base):
        raise ValueError(f"artifact path escapes artifact root: {relative}")
    return root / rel


def ensure_contained_path(path: Path, root: Path, forbidden: Sequence[str | Path] = ()) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing symlink output path: {path}")
    if not is_path_within(path, root):
        raise ValueError(f"output path escapes run_root: {path}")
    for bp in forbidden:
        if is_path_within(path, bp):
            raise ValueError(f"output path resolves inside read-only BASE: {path}")


def write_text_atomic(path: Path, content: str) -> None:
    if path.is_symlink():
        raise ValueError(f"refusing to write through symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_json(path: Path, payload: dict[str, Any]) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Core task / plan / receipt data models
# ---------------------------------------------------------------------------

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
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskConfig:
        payload = dict(data)
        payload["base_repo_snapshots"] = [BaseRepoSnapshot(**s) for s in data.get("base_repo_snapshots", [])]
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
        payload = dict(data)
        payload["checks"] = [CheckSpec(**item) for item in data.get("checks", [])]
        return cls(**payload)

    def get_check(self, check_id: str) -> CheckSpec | None:
        return next((spec for spec in self.checks if spec.check_id == check_id), None)


def compute_plan_digest(plan: CheckPlan) -> str:
    payload = plan.to_dict()
    payload.pop("created_at", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    trust_mode: str = DEFAULT_TRUST_MODE
    plan_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckReceipt:
        return cls(**data)


@dataclass(frozen=True)
class LatestAttempt:
    attempt: int | None
    path: Path | None
    status: str  # not_run | pending | corrupt | <receipt.status>
    receipt: CheckReceipt | None = None


def latest_attempt(run_root: Path, check_id: str) -> LatestAttempt:
    """Select the highest numbered attempt directory without falling back to older passes."""
    directory = run_root / "checks" / check_id
    if not directory.is_dir():
        return LatestAttempt(None, None, "not_run")
    numbered = sorted(
        (int(p.name), p) for p in directory.iterdir() if p.is_dir() and p.name.isdigit()
    )
    if not numbered:
        return LatestAttempt(None, None, "not_run")
    number, path = numbered[-1]
    receipt_path = path / "receipt.json"
    if not receipt_path.is_file():
        return LatestAttempt(number, path, "pending")
    try:
        raw = read_json(receipt_path)
        if not isinstance(raw, dict):
            return LatestAttempt(number, path, "corrupt")
        receipt = CheckReceipt.from_dict(raw)
        if receipt.check_id != check_id or receipt.attempt != number or not receipt.status:
            return LatestAttempt(number, path, "corrupt")
        return LatestAttempt(number, path, receipt.status, receipt)
    except (OSError, ValueError, TypeError, KeyError):
        return LatestAttempt(number, path, "corrupt")


def count_attempts(run_root: Path, check_id: str) -> int:
    directory = run_root / "checks" / check_id
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_dir() and p.name.isdigit())


# ---------------------------------------------------------------------------
# Worktree-safe task pointer lookup & registration
# ---------------------------------------------------------------------------

def private_git_dir(root: Path) -> Path | None:
    marker = root / ".git"
    if marker.is_dir():
        return marker.resolve()
    if marker.is_file():
        text = marker.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir: "):
            directory = (root / text[8:]).resolve()
            if directory.is_dir():
                return directory
    return None


def state_dir() -> Path:
    override = os.environ.get("ADD_EMBODIED_MODEL_STATE_DIR")
    if override:
        return Path(override).expanduser()
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "add-embodied-model"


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
    git_dir = private_git_dir(Path(task.transplant_path))
    if git_dir is not None:
        if any(is_path_within(git_dir, bp) for bp in task.base_paths):
            raise ValueError("refusing to write task pointer into a git-dir inside BASE")
        target_ptr = git_dir / POINTER_NAME
        write_json(target_ptr, pointer)
        written.append(target_ptr)

    state_file = state_dir() / "active.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    with state_file.with_suffix(".lock").open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            registry: dict[str, Any] = {"by_transplant": {}}
            if state_file.is_file():
                try:
                    existing = read_json(state_file)
                    if isinstance(existing.get("by_transplant"), dict):
                        registry["by_transplant"] = existing["by_transplant"]
                except (OSError, json.JSONDecodeError):
                    pass
            registry["by_transplant"][os.path.realpath(task.transplant_path)] = pointer
            write_json(state_file, registry)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    written.append(state_file)
    return written


def find_active_task(cwd: str) -> Path | None:
    explicit = os.environ.get("ADD_EMBODIED_MODEL_RUN_ROOT")
    if explicit:
        task = Path(explicit).expanduser() / "task.json"
        return task if task.is_file() else None
    current = Path(cwd).resolve()
    for root in (current, *current.parents):
        directory = private_git_dir(root)
        if directory is not None:
            pointer = directory / POINTER_NAME
            if pointer.is_file():
                try:
                    task = Path(read_json(pointer)["task_json"])
                    return task if task.is_file() else None
                except (OSError, ValueError, KeyError, TypeError):
                    return None
            break
    registry = state_dir() / "active.json"
    if not registry.is_file():
        return None
    try:
        entries = read_json(registry).get("by_transplant", {})
        for root_str, entry in sorted(entries.items(), key=lambda pair: len(pair[0]), reverse=True):
            if current.is_relative_to(Path(root_str).resolve()):
                task = Path(entry["task_json"])
                return task if task.is_file() else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None


# ---------------------------------------------------------------------------
# Dual-environment probing
# ---------------------------------------------------------------------------

def probe_python_env(role: str, python_exe: str, timeout_sec: int = 15) -> EnvSnapshot:
    resolved_exe = os.path.abspath(str(Path(python_exe).expanduser()))
    real_exe = os.path.realpath(resolved_exe)
    clean_env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    try:
        proc = subprocess.run(
            [resolved_exe, "-c", _ENV_PROBE_CODE],
            capture_output=True, text=True, timeout=timeout_sec, env=clean_env, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return EnvSnapshot(role, resolved_exe, real_exe, probe_error=f"failed to probe {resolved_exe}: {exc}")
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return EnvSnapshot(role, resolved_exe, real_exe, probe_error=f"exit {proc.returncode}: {err}")
    try:
        data = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        return EnvSnapshot(role, resolved_exe, real_exe, probe_error=f"invalid probe JSON: {exc}")
    return EnvSnapshot(
        role=role,
        python_executable=resolved_exe,
        python_realpath=real_exe,
        python_version=data.get("python_version"),
        sys_prefix=data.get("sys_prefix"),
        sys_base_prefix=data.get("sys_base_prefix"),
        cuda_version=data.get("cuda_version"),
        packages=data.get("packages", {}),
    )


def diff_env_snapshots(base: EnvSnapshot, target: EnvSnapshot) -> dict[str, Any]:
    package_diffs = {
        pkg: {"base": base.packages.get(pkg), "target": target.packages.get(pkg)}
        for pkg in TRACKED_PACKAGES
        if base.packages.get(pkg) != target.packages.get(pkg)
    }
    return {
        "python_version": {"base": base.python_version, "target": target.python_version},
        "cuda_version": {"base": base.cuda_version, "target": target.cuda_version},
        "same_sys_prefix": (
            base.sys_prefix is not None
            and target.sys_prefix is not None
            and os.path.realpath(base.sys_prefix) == os.path.realpath(target.sys_prefix)
        ),
        "package_diffs": package_diffs,
    }


# ---------------------------------------------------------------------------
# Code & BASE tree fingerprinting
# ---------------------------------------------------------------------------

def is_git_repo_root(path: str) -> bool:
    real = os.path.realpath(path)
    proc = subprocess.run(["git", "-C", real, "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
    return proc.returncode == 0 and os.path.realpath(proc.stdout.strip()) == real


_LARGE_FILE_BYTES = 10 * 1024 * 1024


def _hash_file_into(h: "hashlib._Hash", rel_label: str, full: Path) -> None:
    h.update(rel_label.encode("utf-8", errors="surrogateescape") + b"\0")
    st = full.stat()
    if st.st_size <= _LARGE_FILE_BYTES:
        h.update(hashlib.sha256(full.read_bytes()).digest())
    else:
        # Fast fingerprint for multi-GB weights: size + mtime + first/last 64KB
        h.update(f"LARGE:{st.st_size}:{st.st_mtime_ns}:".encode("utf-8"))
        with full.open("rb") as fh:
            h.update(hashlib.sha256(fh.read(65536)).digest())
            fh.seek(max(0, st.st_size - 65536))
            h.update(hashlib.sha256(fh.read(65536)).digest())


def compute_tree_fingerprint(root_path: str, *, include_ignored: bool = False) -> str:
    real = os.path.realpath(root_path)
    h = hashlib.sha256()
    root_p = Path(real)
    if is_git_repo_root(real):
        head = subprocess.run(["git", "-C", real, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        h.update(f"HEAD:{head.stdout.strip() if head.returncode == 0 else 'NO_HEAD'}\n".encode())
        diff = subprocess.run(["git", "-C", real, "diff", "HEAD", "--binary"], capture_output=True, check=False)
        h.update(b"DIFF:\n" + diff.stdout)
        ls_cmd = ["git", "-C", real, "ls-files", "--others", "-z"]
        if not include_ignored:
            ls_cmd.insert(4, "--exclude-standard")
        untracked = subprocess.run(ls_cmd, capture_output=True, check=False)
        h.update(b"UNTRACKED:\n")
        for raw in sorted(p.decode("utf-8", errors="surrogateescape") for p in untracked.stdout.split(b"\0") if p):
            if any(part in _IGNORED_PARTS for part in Path(raw).parts) or raw.endswith(_IGNORED_SUFFIXES):
                continue
            full = root_p / raw
            if full.is_file():
                _hash_file_into(h, raw, full)
    else:
        h.update(b"NON_GIT:\n")
        for full in sorted(root_p.rglob("*")):
            if not full.is_file():
                continue
            rel = full.relative_to(root_p)
            if any(part in _IGNORED_PARTS for part in rel.parts) or full.name.endswith(_IGNORED_SUFFIXES):
                continue
            _hash_file_into(h, str(rel), full)
    return f"sha256:{h.hexdigest()}"


def check_base_paths_clean(task: TaskConfig) -> tuple[bool, list[str]]:
    snap_by_real = {s.realpath: s for s in task.base_repo_snapshots}
    dirty: list[str] = []
    for raw_bp in task.base_paths:
        real = os.path.realpath(raw_bp)
        snap = snap_by_real.get(real)
        if snap and snap.content_fingerprint:
            if compute_tree_fingerprint(real, include_ignored=True) != snap.content_fingerprint:
                detail = "content modified"
                if is_git_repo_root(real):
                    st = subprocess.run(["git", "-C", real, "status", "--porcelain", "-uall"], capture_output=True, text=True, check=False)
                    lines = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
                    if lines:
                        detail = ", ".join(lines[:5])
                dirty.append(f"{raw_bp} ({detail})")
        elif is_git_repo_root(real):
            st = subprocess.run(["git", "-C", real, "status", "--porcelain", "-uall"], capture_output=True, text=True, check=False)
            lines = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
            if lines:
                dirty.append(f"{raw_bp} ({', '.join(lines[:5])})")
    return (len(dirty) == 0), dirty


# ---------------------------------------------------------------------------
# Isolated subprocess runner with own-PGID cleanup
# ---------------------------------------------------------------------------

@dataclass
class ProcResult:
    role: str
    cmd: list[str]
    returncode: int
    timed_out: bool
    pid: int
    pgid: int
    duration_sec: float
    stdout_path: Path
    stderr_path: Path


def _record_pid_event(run_root: Path, entry: dict[str, object]) -> None:
    pids_path = run_root / "pids.json"
    pids_path.parent.mkdir(parents=True, exist_ok=True)
    with pids_path.with_suffix(".lock").open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            data: dict[str, Any] = {"runs": []}
            if pids_path.is_file():
                try:
                    loaded = read_json(pids_path)
                    if isinstance(loaded.get("runs"), list):
                        data = loaded
                except (OSError, json.JSONDecodeError):
                    pass
            data["runs"].append(entry)
            write_json(pids_path, data)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _reap_process_group(pgid: int, proc: subprocess.Popen[bytes] | None = None, grace_sec: float = 2.0) -> None:
    if pgid <= 0:
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        if proc is not None:
            proc.poll()
        return
    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        if proc is not None:
            proc.poll()
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    if proc is not None:
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def run_isolated_subprocess(
    *,
    role: str,
    cmd: Sequence[str],
    cwd: str | Path,
    artifact_dir: Path,
    log_dir: Path,
    run_root: Path,
    timeout_sec: int = 600,
    extra_env: Mapping[str, str] | None = None,
) -> ProcResult:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{role}.stdout.log"
    stderr_path = log_dir / f"{role}.stderr.log"

    env = {k: v for k, v in os.environ.items() if k not in _EPHEMERAL_ENV_KEYS}
    env["ADD_EMBODIED_MODEL_ROLE"] = role
    env["ADD_EMBODIED_MODEL_ARTIFACT_DIR"] = str(artifact_dir)
    if role.startswith("base"):
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)

    cmd_list = [str(c) for c in cmd]
    t0 = time.monotonic()
    timed_out, returncode, pid, pgid = False, -1, -1, -1

    with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
        try:
            proc = subprocess.Popen(cmd_list, cwd=str(cwd), env=env, stdout=out_f, stderr=err_f, start_new_session=True)
        except OSError as exc:
            err_f.write(f"failed to launch {cmd_list!r}: {exc}\n".encode("utf-8"))
            return ProcResult(role, cmd_list, 127, False, -1, -1, round(time.monotonic() - t0, 3), stdout_path, stderr_path)

        pid = proc.pid
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid

        try:
            _record_pid_event(run_root, {"role": role, "pid": pid, "pgid": pgid, "cmd": cmd_list, "started_at": utc_now_iso()})
            try:
                returncode = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out, returncode = True, 124
        finally:
            _reap_process_group(pgid, proc=proc)
            _record_pid_event(run_root, {"role": role, "pid": pid, "pgid": pgid, "event": "reaped",
                                         "returncode": returncode, "timed_out": timed_out, "reaped_at": utc_now_iso()})

    return ProcResult(role, cmd_list, returncode, timed_out, pid, pgid, round(time.monotonic() - t0, 3), stdout_path, stderr_path)
