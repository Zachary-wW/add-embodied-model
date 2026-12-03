from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from schema import EnvSnapshot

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

_PROBE_CODE = """
import importlib.metadata as md
import json
import sys

pkgs = [
    "torch",
    "jax",
    "transformers",
    "lerobot",
    "flash-attn",
    "deepspeed",
    "accelerate",
    "numpy",
    "tensorboard",
]
versions = {}
for name in pkgs:
    try:
        versions[name] = md.version(name)
    except md.PackageNotFoundError:
        versions[name] = None

cuda_ver = None
try:
    for dist_name in ("nvidia-cuda-runtime-cu12", "nvidia-cuda-runtime-cu11"):
        try:
            cuda_ver = md.version(dist_name)
            break
        except md.PackageNotFoundError:
            continue
    if cuda_ver is None and versions.get("torch") and "+cu" in versions["torch"]:
        cuda_ver = versions["torch"].split("+cu", 1)[1]
except Exception:
    cuda_ver = None

print(json.dumps({
    "python_version": ".".join(map(str, sys.version_info[:3])),
    "sys_prefix": sys.prefix,
    "sys_base_prefix": getattr(sys, "base_prefix", sys.prefix),
    "cuda_version": cuda_ver,
    "packages": versions,
}))
""".strip()


def probe_python_env(role: str, python_exe: str, timeout_sec: int = 15) -> EnvSnapshot:
    exe_path = Path(python_exe).expanduser()
    resolved_exe = os.path.abspath(str(exe_path))
    real_exe = os.path.realpath(resolved_exe)

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "PYTHONHOME")
    }
    try:
        proc = subprocess.run(
            [resolved_exe, "-c", _PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=clean_env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return EnvSnapshot(
            role=role,
            python_executable=resolved_exe,
            python_realpath=real_exe,
            probe_error=f"failed to probe {resolved_exe}: {exc}",
        )

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return EnvSnapshot(
            role=role,
            python_executable=resolved_exe,
            python_realpath=real_exe,
            probe_error=f"exit {proc.returncode}: {err}",
        )

    try:
        data = json.loads(proc.stdout.strip())
    except json.JSONDecodeError as exc:
        return EnvSnapshot(
            role=role,
            python_executable=resolved_exe,
            python_realpath=real_exe,
            probe_error=f"invalid probe JSON: {exc}",
        )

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
    package_diffs: dict[str, dict[str, str | None]] = {}
    for pkg in TRACKED_PACKAGES:
        b_ver = base.packages.get(pkg)
        t_ver = target.packages.get(pkg)
        if b_ver != t_ver:
            package_diffs[pkg] = {"base": b_ver, "target": t_ver}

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
