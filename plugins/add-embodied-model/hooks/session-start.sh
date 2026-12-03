#!/usr/bin/env python3
"""SessionStart hook for Claude Code, Codex, and Pi.

Reads optional JSON payload on stdin (for `cwd`), locates the active
add-embodied-model task, and emits a compact <=12-line summary. Exits 0
silently when no task is active for the current workspace.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'skills/add-embodied-model/scripts'
sys.path.insert(0, str(SCRIPTS))
from attempts import latest_attempt
from task_lookup import find_active_task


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


def _latest_gate_status(run_root: Path, check_id: str) -> str:
    latest = latest_attempt(run_root, check_id)
    if latest.receipt is None:
        return latest.status
    return 'recorded_' + latest.status + ' (not live-verified)'



def main() -> int:
    runtime = sys.argv[1] if len(sys.argv) > 1 else "generic"
    cwd = _read_stdin_cwd()
    task_path = find_active_task(cwd)
    if task_path is None:
        return 0

    try:
        task = json.loads(task_path.read_text(encoding="utf-8"))
    except Exception:
        return 0

    run_root = Path(task.get("run_root", str(task_path.parent)))
    tol = f"override({task['loss_tol']})" if task.get("loss_tol") is not None else "strict"
    gates = ", ".join(
        f"{cid}={_latest_gate_status(run_root, cid)}"
        for cid in ("registration", "inputs", "train_loss", "eval")
    )
    base_paths = ", ".join(task.get("base_paths", []))

    ledger_path = run_root / 'rounds.json'
    try:
        ledger = json.loads(ledger_path.read_text()) if ledger_path.is_file() else {'rounds': []}
        if not isinstance(ledger, dict) or not isinstance(ledger.get('rounds', []), list):
            raise ValueError('invalid ledger shape')
        rounds = ledger.get('rounds', [])
        latest_state = rounds[-1]['state'] if rounds else 'none'
        repair_summary = f"repairs: {len(rounds)} reserved; latest={latest_state}"
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        repair_summary = 'repairs: ledger unreadable'
    lines = [
        f"[add-embodied-model active task | runtime={runtime}]",
        f"model: {task.get('model')} ({task.get('model_slug')}) | scope: {task.get('scope')} | tol: {tol} | max_rounds: {task.get('max_rounds', 10)}",
        f"base_paths (READ-ONLY): {base_paths}",
        f"transplant: {task.get('transplant_path')} | landing: {task.get('landing_dir')}",
        f"envs: base={task.get('base_env')} | target={task.get('target_env')}",
        f"run_root: {run_root}",
        f"gates (recorded only): {gates}",
        repair_summary,
    ]
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
