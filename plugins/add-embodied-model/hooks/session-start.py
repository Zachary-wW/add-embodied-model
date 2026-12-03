#!/usr/bin/env python3
"""SessionStart hook for Claude Code, Codex, and Pi.

Locates the active add-embodied-model task for `cwd` and emits a compact
<=10-line summary. Exits 0 silently when disabled or when no task is active.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/add-embodied-model/scripts"
sys.path.insert(0, str(SCRIPTS))
from runtime import count_attempts, find_active_task, latest_attempt


def _read_stdin_cwd() -> str:
    if sys.stdin.isatty():
        return os.getcwd()
    try:
        raw = sys.stdin.read().strip()
        if raw:
            payload = json.loads(raw)
            if isinstance(payload, dict) and isinstance(payload.get("cwd"), str) and payload["cwd"]:
                return payload["cwd"]
    except Exception:
        pass
    return os.getcwd()


def main() -> int:
    if os.environ.get("ADD_EMBODIED_MODEL_SESSION_HOOK", "").strip().lower() == "off":
        return 0

    runtime = sys.argv[1] if len(sys.argv) > 1 else "generic"
    task_path = find_active_task(_read_stdin_cwd())
    if task_path is None:
        return 0

    try:
        task = json.loads(task_path.read_text(encoding="utf-8"))
    except Exception:
        return 0

    run_root = Path(task.get("run_root", str(task_path.parent)))
    tol = f"override({task['loss_tol']})" if task.get("loss_tol") is not None else "strict"
    gates = ", ".join(
        f"{cid}={latest_attempt(run_root, cid).status}"
        for cid in ("registration", "inputs", "train_loss", "eval")
    )
    base_paths = ", ".join(task.get("base_paths", []))
    attempts = count_attempts(run_root, "train_loss")
    max_rounds = task.get("max_rounds", 10)

    lines = [
        f"[add-embodied-model active task | runtime={runtime}]",
        f"model: {task.get('model')} ({task.get('model_slug')}) | scope: {task.get('scope')} | tol: {tol} | rounds: {attempts}/{max_rounds}",
        f"base_paths (READ-ONLY): {base_paths}",
        f"transplant: {task.get('transplant_path')} | landing: {task.get('landing_dir')}",
        f"envs: base={task.get('base_env')} | target={task.get('target_env')}",
        f"run_root: {run_root}",
        f"gates (recorded): {gates}",
    ]
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
