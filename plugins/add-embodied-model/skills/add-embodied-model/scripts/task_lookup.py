from __future__ import annotations

import json
import os
from pathlib import Path

POINTER_NAME = "add-embodied-model-active.json"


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
                    task = Path(json.loads(pointer.read_text())["task_json"])
                    return task if task.is_file() else None
                except (OSError, ValueError, KeyError, TypeError):
                    return None
            # A Git workspace must never inherit an ancestor's task pointer.
            break
    registry = state_dir() / "active.json"
    if not registry.is_file():
        return None
    try:
        entries = json.loads(registry.read_text()).get("by_transplant", {})
        for root, entry in sorted(entries.items(), key=lambda pair: len(pair[0]), reverse=True):
            if current.is_relative_to(Path(root).resolve()):
                task = Path(entry["task_json"])
                return task if task.is_file() else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return None
