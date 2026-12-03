from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from schema import read_json, utc_now_iso, write_json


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
    lock_path = pids_path.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            data: dict[str, object] = {"runs": []}
            if pids_path.is_file():
                try:
                    loaded = read_json(pids_path)
                    if isinstance(loaded.get("runs"), list):
                        data = loaded
                except (OSError, json.JSONDecodeError):
                    pass
            runs = data["runs"]
            assert isinstance(runs, list)
            runs.append(entry)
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


_EPHEMERAL_ENV_KEYS = frozenset({"PYTHONPATH", "PYTHONHOME", "PWD", "OLDPWD", "SHLVL", "_"})


def isolated_environment(role: str, artifact_dir: Path, extra_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key not in _EPHEMERAL_ENV_KEYS}
    env["ADD_EMBODIED_MODEL_ROLE"] = role
    env["ADD_EMBODIED_MODEL_ARTIFACT_DIR"] = str(artifact_dir)
    if role.startswith("base"):
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_env:
        env.update(extra_env)
    return env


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
    """Run a command in an isolated process group with stripped PYTHONPATH and self-PGID reaping."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{role}.stdout.log"
    stderr_path = log_dir / f"{role}.stderr.log"

    env = isolated_environment(role, artifact_dir, extra_env)

    cmd_list = [str(c) for c in cmd]
    t0 = time.monotonic()
    timed_out = False
    returncode = -1
    pid = -1
    pgid = -1

    with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
        try:
            proc = subprocess.Popen(
                cmd_list,
                cwd=str(cwd),
                env=env,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
        except OSError as exc:
            err_f.write(f"failed to launch {cmd_list!r}: {exc}\n".encode("utf-8"))
            return ProcResult(
                role=role,
                cmd=cmd_list,
                returncode=127,
                timed_out=False,
                pid=-1,
                pgid=-1,
                duration_sec=round(time.monotonic() - t0, 3),
                stdout_path=stdout_path,
                stderr_path=stderr_path,
            )

        pid = proc.pid
        try:
            pgid = os.getpgid(pid)
        except OSError:
            pgid = pid

        try:
            _record_pid_event(
                run_root,
                {
                    "role": role,
                    "pid": pid,
                    "pgid": pgid,
                    "cmd": cmd_list,
                    "started_at": utc_now_iso(),
                    "reaped_at": None,
                },
            )
            try:
                returncode = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                returncode = 124
        finally:
            _reap_process_group(pgid, proc=proc)
            _record_pid_event(
                run_root,
                {
                    "role": role,
                    "pid": pid,
                    "pgid": pgid,
                    "event": "reaped",
                    "returncode": returncode,
                    "timed_out": timed_out,
                    "reaped_at": utc_now_iso(),
                },
            )

    return ProcResult(
        role=role,
        cmd=cmd_list,
        returncode=returncode,
        timed_out=timed_out,
        pid=pid,
        pgid=pgid,
        duration_sec=round(time.monotonic() - t0, 3),
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )
