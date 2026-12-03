from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LatestAttempt:
    attempt: int | None
    path: Path | None
    status: str
    receipt: dict[str, Any] | None = None


def latest_attempt(run_root: Path, check_id: str) -> LatestAttempt:
    directory = run_root / "checks" / check_id
    paths = [p for p in directory.iterdir() if p.is_dir() and p.name.isdigit()] if directory.is_dir() else []
    if not paths:
        return LatestAttempt(None, None, "not_run")
    path = max(paths, key=lambda p: int(p.name))
    number = int(path.name)
    receipt_path = path / "receipt.json"
    if not receipt_path.is_file():
        return LatestAttempt(number, path, "pending")
    try:
        receipt = json.loads(receipt_path.read_text())
        if (not isinstance(receipt, dict) or receipt.get("attempt") != number or
                receipt.get("check_id") != check_id or
                receipt.get("status") not in ("pass", "fail", "not_run", "inconclusive", "stale") or
                not isinstance(receipt.get("message", ""), str) or
                any(not isinstance(receipt.get(key, {}), dict) for key in ("binding", "metrics", "symptom"))):
            raise ValueError("receipt identity/status mismatch")
    except (OSError, ValueError):
        return LatestAttempt(number, path, "corrupt")
    return LatestAttempt(number, path, receipt["status"], receipt)
