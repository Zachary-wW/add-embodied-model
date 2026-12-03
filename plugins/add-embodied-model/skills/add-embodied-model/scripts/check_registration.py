from __future__ import annotations

import ast
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from runtime import TaskConfig


def _has_register_model_decorator(text: str, slug: str) -> bool:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call):
                continue
            func = dec.func
            name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
            if name != "register_model":
                continue
            args = list(dec.args) + [kw.value for kw in dec.keywords if kw.arg in ("name", "model_type")]
            if any(isinstance(a, ast.Constant) and a.value == slug for a in args):
                return True
    return False


def _dict_assign_contains_key(text: str, target_names: set[str], key: str) -> bool:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        value = None
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & target_names:
                value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in target_names:
            value = node.value
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in target_names:
            sl = node.slice
            if isinstance(sl, ast.Constant) and sl.value == key:
                return True
        if isinstance(value, ast.Dict):
            if any(isinstance(k, ast.Constant) and k.value == key for k in value.keys):
                return True
    return False

ALLOWED_DATASET_SUBDIRS = frozenset({"transforms", "__pycache__"})

_PROBE_ON_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "env probe defaults to ON",
        re.compile(
            r"""os\.(?:environ\.get|getenv)\(\s*["'](WPROBE|VPROBE2|GRAD_PROBE)["']\s*,\s*["']?(?:1|true|True|yes|on)["']?\s*\)"""
        ),
    ),
    (
        "parity seed env defaults to non-empty/non-zero",
        re.compile(
            r"""os\.(?:environ\.get|getenv)\(\s*["'](PARITY_DATA_SEED|PARITY_FM_SEED)["']\s*,\s*(?:["'](?!0?["']|false["']|False["']|none["']|None["'])[^"']+["']|[1-9]\d*|True)\s*\)"""
        ),
    ),
    (
        "probe constant hardcoded True",
        re.compile(r"""^\s*(WPROBE|VPROBE2|GRAD_PROBE)\s*=\s*(?:True|1)\b""", re.MULTILINE),
    ),
    (
        "lr_step0_unscaled defaults to True",
        re.compile(r"""\blr_step0_unscaled\s*(?::\s*bool\s*)?=\s*True\b"""),
    ),
]


@dataclass
class RegistrationReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checked_files: int = 0
    details: dict[str, Any] = field(default_factory=dict)


def _discover_base_package_names(base_paths: list[str]) -> set[str]:
    names: set[str] = set()
    for bp in base_paths:
        root = Path(bp)
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if child.is_dir() and (child / "__init__.py").is_file():
                if child.name not in ("tests", "test", "scripts", "configs", "docs", "tools", "examples"):
                    names.add(child.name)
    return names


def _collect_scoped_python_files(task: TaskConfig) -> list[Path]:
    transplant = Path(task.transplant_path)
    landing = transplant / task.landing_dir
    slug = task.model_slug
    files: dict[str, Path] = {}

    candidate_dirs = [
        landing / "model" / slug,
        landing / "data" / "datasets" / slug,
        landing / "train" / "trainers" / "custom" / slug,
        landing / "eval",
    ]
    for d in candidate_dirs:
        if not d.is_dir():
            continue
        if d.name == "eval":
            for fp in d.rglob(f"*{slug}*.py"):
                if "__pycache__" not in fp.parts:
                    files[str(fp)] = fp
        else:
            for fp in d.rglob("*.py"):
                if "__pycache__" not in fp.parts:
                    files[str(fp)] = fp

    explicit_files = [
        landing / "train" / "trainers" / "custom" / f"{slug}.py",
        landing / "train" / "config_map.py",
        landing / "data" / "datasets" / "dataset_builder.py",
        landing / "data" / "datasets" / "sampler_builder.py",
        landing / "train" / "trainers" / "trainer_builder.py",
    ]
    for fp in explicit_files:
        if fp.is_file():
            files[str(fp)] = fp

    # Also inspect any git-modified or untracked Python files inside transplant_path (-uall expands untracked dirs)
    status = subprocess.run(
        ["git", "-C", str(transplant), "status", "--porcelain", "-uall"],
        capture_output=True,
        text=True,
        check=False,
    )
    if status.returncode == 0:
        for line in status.stdout.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip()
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1]
            fp = transplant / rel
            if fp.is_file() and fp.suffix == ".py" and "__pycache__" not in fp.parts:
                files[str(fp)] = fp

    return sorted(files.values())


def run_static_registration_check(task: TaskConfig) -> RegistrationReport:
    transplant = Path(task.transplant_path)
    landing = transplant / task.landing_dir
    slug = task.model_slug
    violations: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {"model_slug": slug, "scope": task.scope}

    # 1. Model package and @register_model check (required unless scope == "data")
    if task.scope != "data":
        model_dir = landing / "model" / slug
        modeling_file = model_dir / f"modeling_{slug}.py"
        cfg_candidates = [
            model_dir / f"model_configuration_{slug}.py",
            model_dir / f"modeling_configuration_{slug}.py",
        ]
        if not model_dir.is_dir():
            violations.append(f"missing model package directory: {model_dir.relative_to(transplant)}")
        else:
            if not modeling_file.is_file():
                violations.append(
                    f"missing modeling module (required by model/registry.py auto-import): {modeling_file.relative_to(transplant)}"
                )
            else:
                text = modeling_file.read_text(encoding="utf-8", errors="ignore")
                if not _has_register_model_decorator(text, slug):
                    violations.append(
                        f"{modeling_file.relative_to(transplant)} does not call @register_model('{slug}')"
                    )
            if not any(c.is_file() for c in cfg_candidates):
                violations.append(
                    f"missing model config module: {(model_dir / f'model_configuration_{slug}.py').relative_to(transplant)}"
                )

        if task.scope in ("all", "train"):
            config_map = landing / "train" / "config_map.py"
            if config_map.is_file():
                cm_text = config_map.read_text(encoding="utf-8", errors="ignore")
                if not _dict_assign_contains_key(cm_text, {"MODEL_SCHEMA"}, slug):
                    violations.append(
                        f"{config_map.relative_to(transplant)} does not register '{slug}' in MODEL_SCHEMA"
                    )
            else:
                violations.append(f"missing LoongForge config_map.py: {config_map.relative_to(transplant)}")

    # 2. Data directory flat layout contract matching datasets/xvla/ (required unless scope == "eval")
    datasets_root = landing / "data" / "datasets"
    model_ds_dir = datasets_root / slug
    if task.scope != "eval":
        if not model_ds_dir.is_dir():
            violations.append(
                f"missing model dataset directory: {model_ds_dir.relative_to(transplant)}"
            )
        else:
            illegal_subdirs: list[str] = []
            custom_py_files: list[str] = []
            for entry in sorted(model_ds_dir.iterdir()):
                if entry.is_dir():
                    if entry.name not in ALLOWED_DATASET_SUBDIRS:
                        illegal_subdirs.append(entry.name)
                elif entry.is_file() and entry.suffix == ".py" and entry.name != "__init__.py":
                    custom_py_files.append(entry.name)

            if illegal_subdirs:
                violations.append(
                    f"data/datasets/{slug}/ must stay flat like datasets/xvla/ (only 'transforms/' subdir allowed); "
                    f"found illegal subdirs: {illegal_subdirs}"
                )

            transforms_dir = model_ds_dir / "transforms"
            if transforms_dir.is_dir():
                nested_in_transforms = [
                    e.name for e in sorted(transforms_dir.iterdir())
                    if e.is_dir() and e.name != "__pycache__"
                ]
                if nested_in_transforms:
                    violations.append(
                        f"data/datasets/{slug}/transforms/ must not contain nested subdirs: {nested_in_transforms}"
                    )

            details["custom_dataset_files"] = custom_py_files
            if custom_py_files:
                ds_builder = datasets_root / "dataset_builder.py"
                if ds_builder.is_file():
                    builder_text = ds_builder.read_text(encoding="utf-8", errors="ignore")
                    if not _dict_assign_contains_key(builder_text, {"_DATASET_STRATEGY_LOADERS"}, slug):
                        violations.append(
                            f"custom dataset files {custom_py_files} present in data/datasets/{slug}/ "
                            f"but '{slug}' is not registered in {ds_builder.relative_to(transplant)}"
                        )

        if datasets_root.is_dir():
            stray_root_files = [
                f.name
                for f in sorted(datasets_root.iterdir())
                if f.is_file() and f.suffix == ".py" and slug in f.name
            ]
            if stray_root_files:
                violations.append(
                    f"model dataset files dumped in data/datasets/ root instead of data/datasets/{slug}/: {stray_root_files}"
                )

    # 3. Scan scoped Python files for base_paths leaks and default-ON parity probes
    base_pkg_names = _discover_base_package_names(task.base_paths)
    base_real_paths = [os.path.realpath(bp) for bp in task.base_paths]
    base_raw_paths = list(task.base_paths)
    scoped_files = _collect_scoped_python_files(task)

    import_patterns = [
        (pkg, re.compile(rf"""^\s*(?:from\s+{re.escape(pkg)}(?:\.|\s+import)|import\s+{re.escape(pkg)}\b)""", re.MULTILINE))
        for pkg in sorted(base_pkg_names)
    ]

    for fp in scoped_files:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        rel = str(fp.relative_to(transplant))

        for raw_bp, real_bp in zip(base_raw_paths, base_real_paths):
            if raw_bp in text or real_bp in text:
                violations.append(f"hardcoded read-only base_path reference in {rel}: {raw_bp}")

        for pkg, pat in import_patterns:
            if pat.search(text):
                violations.append(f"prohibited import of upstream BASE package '{pkg}' in {rel}")

        for label, pat in _PROBE_ON_PATTERNS:
            if pat.search(text):
                violations.append(f"parity probe not default-OFF ({label}) in {rel}")

    # 4. Eval internal file leak check (open-source LoongForge must not commit _internal eval files)
    eval_examples_dir = transplant / "examples" / "embodied" / slug / "eval"
    if eval_examples_dir.is_dir():
        internal_files = [
            str(p.relative_to(transplant))
            for p in sorted(eval_examples_dir.rglob("*_internal*"))
            if p.is_file()
        ]
        if internal_files:
            violations.append(
                f"open-source LoongForge must not include _internal eval files: {internal_files}"
            )

    details["base_packages_checked"] = sorted(base_pkg_names)
    details["checked_files_count"] = len(scoped_files)

    return RegistrationReport(
        passed=len(violations) == 0,
        violations=violations,
        warnings=warnings,
        checked_files=len(scoped_files),
        details=details,
    )
