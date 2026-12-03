from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

from schema import TaskConfig

_IGNORED_PARTS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache"})
_IGNORED_SUFFIXES = (".pyc", ".pyo")


def is_git_repo_root(path: str) -> bool:
    real = os.path.realpath(path)
    proc = subprocess.run(
        ["git", "-C", real, "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return os.path.realpath(proc.stdout.strip()) == real


def compute_tree_fingerprint(root_path: str) -> str:
    """Compute a deterministic content fingerprint for a Git repo root or plain directory."""
    real = os.path.realpath(root_path)
    h = hashlib.sha256()

    if is_git_repo_root(real):
        head_proc = subprocess.run(
            ["git", "-C", real, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        head = head_proc.stdout.strip() if head_proc.returncode == 0 else "NO_HEAD"
        h.update(f"HEAD:{head}\n".encode("utf-8"))

        diff_proc = subprocess.run(
            ["git", "-C", real, "diff", "HEAD", "--binary"],
            capture_output=True,
            check=False,
        )
        h.update(b"DIFF:\n")
        h.update(diff_proc.stdout)

        untracked_proc = subprocess.run(
            ["git", "-C", real, "ls-files", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            check=False,
        )
        untracked_rel = sorted(
            p.decode("utf-8", errors="surrogateescape")
            for p in untracked_proc.stdout.split(b"\0")
            if p
        )
        h.update(b"UNTRACKED:\n")
        root_p = Path(real)
        for rel in untracked_rel:
            rel_p = Path(rel)
            if any(part in _IGNORED_PARTS for part in rel_p.parts):
                continue
            if rel.endswith(_IGNORED_SUFFIXES):
                continue
            full = root_p / rel
            if not full.is_file():
                continue
            h.update(rel.encode("utf-8", errors="surrogateescape") + b"\0")
            h.update(hashlib.sha256(full.read_bytes()).digest())
    else:
        h.update(b"NON_GIT:\n")
        root_p = Path(real)
        for full in sorted(root_p.rglob("*")):
            if not full.is_file():
                continue
            rel_p = full.relative_to(root_p)
            if any(part in _IGNORED_PARTS for part in rel_p.parts):
                continue
            if full.name.endswith(_IGNORED_SUFFIXES):
                continue
            h.update(str(rel_p).encode("utf-8") + b"\0")
            h.update(hashlib.sha256(full.read_bytes()).digest())

    return f"sha256:{h.hexdigest()}"


def compute_transplant_fingerprint(transplant_path: str) -> str:
    return compute_tree_fingerprint(transplant_path)


def check_base_paths_clean(task: TaskConfig) -> tuple[bool, list[str]]:
    """Verify no read-only base_path (Git or non-Git) was modified since `prepare`."""
    snap_by_real = {s.realpath: s for s in task.base_repo_snapshots}
    dirty_repos: list[str] = []

    for raw_bp in task.base_paths:
        real = os.path.realpath(raw_bp)
        snap = snap_by_real.get(real)

        if snap and snap.content_fingerprint:
            cur_fp = compute_tree_fingerprint(real)
            if cur_fp != snap.content_fingerprint:
                detail = "content modified"
                if is_git_repo_root(real):
                    st = subprocess.run(
                        ["git", "-C", real, "status", "--porcelain", "-uall"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    lines = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
                    if lines:
                        detail = ", ".join(lines[:5])
                dirty_repos.append(f"{raw_bp} ({detail})")
            continue

        if is_git_repo_root(real):
            status_proc = subprocess.run(
                ["git", "-C", real, "status", "--porcelain", "-uall"],
                capture_output=True,
                text=True,
                check=False,
            )
            cur_dirty = [ln.strip() for ln in status_proc.stdout.splitlines() if ln.strip()]
            if cur_dirty:
                dirty_repos.append(f"{raw_bp} ({', '.join(cur_dirty[:5])})")

    return (len(dirty_repos) == 0), dirty_repos
