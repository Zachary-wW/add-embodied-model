#!/usr/bin/env python3
"""PreToolUse hook (Edit|Write only): hard-block writes inside read-only base_paths.

Exit codes:
  0 - allow tool call
  2 - deny tool call (stderr carries the reason for the model/harness)
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parents[1] / 'skills/add-embodied-model/scripts'
sys.path.insert(0, str(SCRIPTS))
from runtime import find_active_task

EDIT_WRITE_TOOLS = frozenset({"edit", "write", "multiedit", "notebookedit"})
_UNICODE_WS_RE = re.compile(r"[\u00A0\u2000-\u200A\u202F\u205F\u3000]")


def _normalize_raw_paths(raw_path: str) -> list[str]:
    cleaned = _UNICODE_WS_RE.sub(" ", raw_path.strip())
    if cleaned.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(cleaned)
        cleaned = urllib.request.url2pathname(parsed.path)
    candidates = [cleaned]
    # Pi strips at most one leading '@'; check both raw and single-stripped forms.
    if cleaned.startswith("@"):
        candidates.append(cleaned[1:].strip())
    return list(dict.fromkeys(c for c in candidates if c))


def _resolve_target_paths(raw_path: str, cwd: str) -> list[Path]:
    resolved: list[Path] = []
    for normalized in _normalize_raw_paths(raw_path):
        p = Path(normalized).expanduser()
        if not p.is_absolute():
            p = Path(cwd) / p
        resolved.append(Path(os.path.realpath(str(p))))
    return resolved


def _is_within(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def _collect_protected_base_paths(cwd: str) -> list[Path]:
    task_file = find_active_task(cwd)
    if task_file is None:
        return []
    try:
        data = json.loads(task_file.read_text(encoding='utf-8'))
        return list(dict.fromkeys(Path(os.path.realpath(os.path.expanduser(path)))
                                 for path in data.get('base_paths', []) if isinstance(path, str) and path))
    except (OSError, ValueError, TypeError):
        return []


def _extract_target_paths(tool_input: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for key in ("file_path", "filePath", "path", "notebook_path", "notebookPath", "target_file", "targetFile"):
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            paths.append(val.strip())
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                for key in ("file_path", "filePath", "path"):
                    val = item.get(key)
                    if isinstance(val, str) and val.strip():
                        paths.append(val.strip())
    return paths


def main() -> int:
    raw = sys.stdin.read()
    default_cwd = os.getcwd()

    if not raw.strip():
        protected = _collect_protected_base_paths(default_cwd)
        if protected:
            print(
                "BLOCKED: guard-base-readonly received empty hook payload while active base_paths are protected.",
                file=sys.stderr,
            )
            return 2
        return 0

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        protected = _collect_protected_base_paths(default_cwd)
        if protected:
            print(
                f"BLOCKED: guard-base-readonly received malformed JSON while active base_paths are protected ({exc}).",
                file=sys.stderr,
            )
            return 2
        return 0

    if not isinstance(payload, dict):
        protected = _collect_protected_base_paths(default_cwd)
        if protected:
            print(
                "BLOCKED: guard-base-readonly expected a JSON object payload while active base_paths are protected.",
                file=sys.stderr,
            )
            return 2
        return 0

    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "").strip().lower()
    if tool_name not in EDIT_WRITE_TOOLS:
        return 0

    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) and payload.get("cwd") else default_cwd
    protected = _collect_protected_base_paths(cwd)
    if not protected:
        return 0

    tool_input = payload.get("tool_input") if isinstance(payload.get("tool_input"), dict) else payload.get("input")
    if not isinstance(tool_input, dict):
        print(
            "BLOCKED: guard-base-readonly could not read tool_input while active base_paths are protected.",
            file=sys.stderr,
        )
        return 2

    target_paths = _extract_target_paths(tool_input)
    if not target_paths:
        print(
            f"BLOCKED: guard-base-readonly could not extract target path from {tool_name} payload "
            "while active base_paths are protected.",
            file=sys.stderr,
        )
        return 2
    for raw_target in target_paths:
        for resolved in _resolve_target_paths(raw_target, cwd):
            for base_path in protected:
                if _is_within(resolved, base_path):
                    print(
                        f"BLOCKED: refusing {tool_name} to read-only BASE path '{resolved}' "
                        f"(inside protected base_path '{base_path}'). "
                        f"Edit only inside transplant_path.",
                        file=sys.stderr,
                    )
                    return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
