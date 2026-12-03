#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_registration import run_static_registration_check
from check_train_loss import compare_train_loss_series, has_metrics_artifact, load_run_series
from report import generate_audit_report
from runtime import (
    DEFAULT_LANDING_DIR,
    DEFAULT_MAX_ROUNDS,
    VALID_SCOPES,
    BaseRepoSnapshot,
    CheckPlan,
    CheckReceipt,
    CheckSpec,
    TaskConfig,
    check_base_paths_clean,
    compute_plan_digest,
    compute_tree_fingerprint,
    diff_env_snapshots,
    ensure_contained_path,
    is_git_repo_root,
    is_path_within,
    latest_attempt,
    normalize_model_slug,
    private_git_dir,
    probe_python_env,
    read_json,
    record_active_task,
    run_isolated_subprocess,
    safe_artifact,
    state_dir,
    write_json,
)

VALID_CHECK_IDS = ("registration", "inputs", "train_loss", "eval")


def _absolute(raw: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(raw)))


def _looks_like_loongforge(root: Path, landing_dir: str) -> bool:
    landing = root / landing_dir
    return (landing / "model").is_dir() and ((landing / "data").is_dir() or (landing / "train").is_dir())


def _snapshot_repo(path: Path) -> BaseRepoSnapshot:
    real = str(path.resolve())
    snap = BaseRepoSnapshot(
        str(path), real, is_git_repo_root(real),
        content_fingerprint=compute_tree_fingerprint(real, include_ignored=True),
    )
    if snap.is_git_repo:
        head = subprocess.run(["git", "-C", real, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        snap.head_commit = head.stdout.strip() if head.returncode == 0 else None
        status = subprocess.run(["git", "-C", real, "status", "--porcelain", "-uall"], capture_output=True, text=True, check=False)
        snap.dirty_files = [ln.strip() for ln in status.stdout.splitlines() if ln.strip()]
    return snap


def _build_check_plan(task: TaskConfig, args: argparse.Namespace) -> CheckPlan:
    train = task.scope in ("all", "train")
    evaluation = task.scope in ("all", "eval")
    tolerance = "override" if task.loss_tol is not None else "strict"
    return CheckPlan(
        task.model, task.model_slug, task.scope, tolerance, task.loss_tol, task.max_rounds,
        checks=[
            CheckSpec("registration", True, True, "Static LoongForge contract check + optional target runtime smoke", timeout_sec=120),
            CheckSpec("inputs", train or task.scope == "data", False, "Optional Rule 1 dual-env dataloader checksum comparison", timeout_sec=600),
            CheckSpec(
                "train_loss", train, train,
                "Dual-env 5-10 step fp32 total/subloss and grad norm comparison",
                timeout_sec=1800, tolerance_policy=tolerance, loss_tol=task.loss_tol,
                numerical_mode=args.numerical_mode, step_origin=args.step_origin, num_steps=args.num_steps,
                total_loss_channel=args.total_loss_channel,
                subloss_channels=args.loss_channel or [],
                grad_channels=args.grad_channel or ["grad_norm"],
            ),
            CheckSpec(
                "eval", evaluation, evaluation,
                "Closed-loop eval runner execution under vla-model-eval-adapter",
                timeout_sec=1800, eval_benchmark=args.eval_benchmark, eval_layer=args.eval_layer,
            ),
        ],
    )


def _expand_cmd(raw: str | list[str], task: TaskConfig, role: str, artifact: Path, run_idx: int) -> list[str]:
    repl = {
        "python": task.base_env if role == "base" else task.target_env,
        "artifact_dir": str(artifact),
        "run_idx": str(run_idx),
        "run_root": task.run_root,
        "transplant_path": task.transplant_path,
        "base_path": task.base_paths[0],
        "model": task.model,
        "model_slug": task.model_slug,
    }
    tokens = shlex.split(raw) if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for tok in tokens:
        for k, v in repl.items():
            tok = tok.replace("{" + k + "}", v)
        out.append(tok)
    return out


def _next_attempt_dir(run_root: Path, check_id: str) -> tuple[int, Path]:
    directory = run_root / "checks" / check_id
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        nums = [int(p.name) for p in directory.iterdir() if p.is_dir() and p.name.isdigit()]
        num = max(nums, default=0) + 1
        attempt_dir = directory / f"{num:03d}"
        try:
            attempt_dir.mkdir()
            break
        except FileExistsError:
            continue
    for role in ("base", "target", "diff"):
        (attempt_dir / "artifacts" / role).mkdir(parents=True)
    return num, attempt_dir


def _collect_artifacts(attempt_dir: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for role in ("base", "target", "diff"):
        root = attempt_dir / "artifacts" / role
        out[role] = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) if root.is_dir() else []
    return out


def _run_commands(task: TaskConfig, attempt_dir: Path, commands: list[dict[str, Any]], timeout_sec: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for cmd in commands:
        res = run_isolated_subprocess(
            role=f"{cmd['role']}_run{cmd['index']}",
            cmd=cmd["argv"],
            cwd=cmd["cwd"],
            artifact_dir=Path(cmd["artifact"]),
            log_dir=attempt_dir,
            run_root=Path(task.run_root),
            timeout_sec=timeout_sec,
            extra_env=cmd.get("extra_env"),
        )
        results.append({
            "role": cmd["role"],
            "index": cmd["index"],
            "returncode": res.returncode,
            "timed_out": res.timed_out,
            "duration_sec": res.duration_sec,
            "argv": res.cmd,
        })
        if res.returncode != 0:
            break
    return results


def _verify_runs_and_artifacts(
    attempt_dir: Path, commands: list[dict[str, Any]], results: list[dict[str, Any]], expect: dict[str, list[str]]
) -> None:
    if any(r["returncode"] != 0 for r in results):
        raise ValueError(f"check command failed: {results[-1]}")
    anchor = attempt_dir / "artifacts"
    for cmd in commands:
        root = Path(cmd["artifact"])
        role_dir = anchor / cmd["role"]
        if role_dir.is_symlink() or not is_path_within(role_dir, anchor):
            raise ValueError(f"artifact role directory escaped attempt root: {role_dir}")
        if root.is_symlink() or not is_path_within(root, role_dir):
            raise ValueError(f"artifact directory escaped attempt root: {root}")
        for rel in expect.get(cmd["role"], []):
            path = safe_artifact(root, rel, anchor=role_dir)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing or empty declared artifact despite exit 0: {rel}")


def _role_env(task: TaskConfig, role: str) -> dict[str, str]:
    py_exe = Path(task.base_env if role == "base" else task.target_env)
    bin_dir = str(py_exe.parent)
    cur_path = os.environ.get("PATH", "")
    env: dict[str, str] = {"PATH": f"{bin_dir}:{cur_path}" if cur_path else bin_dir}
    if role == "target":
        env["PYTHONPATH"] = task.transplant_path
    return env


# ---------------------------------------------------------------------------
# Subcommand: prepare
# ---------------------------------------------------------------------------

def cmd_prepare(args: argparse.Namespace) -> int:
    bases = list(dict.fromkeys(
        str(_absolute(part.strip())) for raw in args.base_paths for part in raw.split(",") if part.strip()
    ))
    target = _absolute(args.transplant_path)
    slug = normalize_model_slug(args.model)
    root = _absolute(args.run_root) if args.run_root else Path("/tmp/add-embodied-model") / slug

    if not bases or any(not Path(p).is_dir() for p in bases) or not target.is_dir():
        raise ValueError("base_paths and transplant_path must be existing directories")
    if any(is_path_within(target, bp) or is_path_within(bp, target) for bp in bases):
        raise ValueError("base_path and transplant_path overlap or nest inside each other")
    if not _looks_like_loongforge(target, args.landing_dir) or any(_looks_like_loongforge(Path(bp), args.landing_dir) for bp in bases):
        raise ValueError("suspected base_paths / transplant_path role swap or invalid LoongForge target")
    if any(is_path_within(root, bp) or is_path_within(state_dir(), bp) for bp in bases):
        raise ValueError("run_root and state_dir must be outside all read-only base_paths")
    if is_path_within(root, target):
        raise ValueError("run_root must be outside transplant_path to avoid self-staling fingerprints")
    git_dir = private_git_dir(target)
    if git_dir and any(is_path_within(git_dir, bp) for bp in bases):
        raise ValueError("refusing task pointer git-dir inside BASE")

    base_py, target_py = str(_absolute(args.base_env)), str(_absolute(args.target_env))
    if base_py == target_py:
        raise ValueError("base_env and target_env must be isolated Python interpreters")
    for label, path in (("base_env", base_py), ("target_env", target_py)):
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            raise ValueError(f"{label} is not an executable Python interpreter: {path}")

    base_env, target_env = probe_python_env("base", base_py), probe_python_env("target", target_py)
    if base_env.probe_error or target_env.probe_error:
        raise ValueError(base_env.probe_error or target_env.probe_error)
    if os.path.realpath(base_env.sys_prefix or "") == os.path.realpath(target_env.sys_prefix or ""):
        raise ValueError("base_env and target_env share the same Python environment prefix")

    assets: dict[str, str | None] = {}
    for name in ("tokenizer", "ckpt", "datasets"):
        raw = getattr(args, name)
        if raw is not None and not _absolute(raw).exists():
            raise ValueError(f"declared {name} path does not exist: {raw}")
        assets[name] = str(_absolute(raw)) if raw is not None else None

    if args.max_rounds < 1:
        raise ValueError("--max-rounds must be >= 1")
    if args.loss_tol is not None and (not math.isfinite(args.loss_tol) or args.loss_tol <= 0):
        raise ValueError("--loss-tol must be a finite number > 0")
    if not 5 <= args.num_steps <= 10:
        raise ValueError("--num-steps must be 5-10 for train_loss acceptance")
    if args.step_origin < 0:
        raise ValueError("--step-origin must be >= 0")

    old = TaskConfig.from_dict(read_json(root / "task.json")) if (root / "task.json").is_file() else None
    if old and (old.transplant_path != str(target) or old.base_paths != bases or old.model_slug != slug):
        raise ValueError("run_root belongs to another task; choose a unique run_root")
    if old and not check_base_paths_clean(old)[0]:
        raise ValueError("BASE mutated since prepare; re-prepare cannot replace its content baseline")

    task = TaskConfig(
        model=args.model, model_slug=slug, base_paths=bases, transplant_path=str(target),
        landing_dir=args.landing_dir.strip("/"), scope=args.scope,
        base_env=base_py, target_env=target_py, run_root=str(root),
        **assets, loss_tol=args.loss_tol, max_rounds=args.max_rounds,
        base_repo_snapshots=old.base_repo_snapshots if old else [_snapshot_repo(Path(p)) for p in bases],
    )
    root.mkdir(parents=True, exist_ok=True)
    for rel_sub in ("checks", "env", "task.json", "check-plan.json", "pids.json", "env/base-env.json", "env/target-env.json"):
        ensure_contained_path(root / rel_sub, root, forbidden=bases)
    (root / "checks").mkdir(exist_ok=True)
    (root / "env").mkdir(exist_ok=True)
    write_json(root / "task.json", task.to_dict())
    write_json(root / "check-plan.json", _build_check_plan(task, args).to_dict())
    write_json(root / "env/base-env.json", asdict(base_env))
    write_json(root / "env/target-env.json", {**asdict(target_env), "env_diff": diff_env_snapshots(base_env, target_env)})
    if not (root / "pids.json").exists():
        write_json(root / "pids.json", {"runs": []})
    record_active_task(task)

    print(
        f"model = {task.model} ({task.model_slug})\n"
        f"base_paths (RO) = {', '.join(bases)}\n"
        f"transplant_path = {target}\n"
        f"landing_dir = {task.landing_dir}\n"
        f"scope = {task.scope}\n"
        f"base_env = {base_py}\n"
        f"target_env = {target_py}\n"
        f"run_root = {root}\n"
        f"numerical_mode = {args.numerical_mode} | max_rounds = {task.max_rounds}"
    )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: check <id>
# ---------------------------------------------------------------------------

def cmd_check(args: argparse.Namespace) -> int:
    root = _absolute(args.run_root)
    task = TaskConfig.from_dict(read_json(root / "task.json"))
    if Path(task.run_root).resolve() != root.resolve():
        raise ValueError("task run_root identity mismatch")
    plan = CheckPlan.from_dict(read_json(root / "check-plan.json"))
    spec = plan.get_check(args.check_id)
    if spec is None:
        raise ValueError(f"unknown check id: {args.check_id}")

    runs_per_side = args.runs_per_side if args.runs_per_side is not None else spec.runs_per_side
    if runs_per_side < 1:
        raise ValueError("--runs-per-side must be >= 1")
    timeout = args.timeout if args.timeout is not None else spec.timeout_sec
    if timeout < 1:
        raise ValueError("--timeout must be >= 1")

    attempt, attempt_dir = _next_attempt_dir(root, args.check_id)
    pre_fp = compute_tree_fingerprint(task.transplant_path)
    plan_digest = compute_plan_digest(plan)
    base_raw = args.base_cmd or spec.base_cmd
    target_raw = args.target_cmd or spec.target_cmd
    expect = {
        "base": args.expect_base or spec.expected_base_artifacts,
        "target": args.expect_target or spec.expected_target_artifacts,
    }
    loss_tol = args.loss_tol if args.loss_tol is not None else task.loss_tol

    commands: list[dict[str, Any]] = []
    n_runs = runs_per_side if args.check_id == "train_loss" else 1
    for idx in range(1, n_runs + 1):
        for role, raw in (("base", base_raw), ("target", target_raw)):
            if not raw or (role == "base" and args.check_id not in ("inputs", "train_loss")):
                continue
            artifact = attempt_dir / "artifacts" / role
            if args.check_id == "train_loss" and n_runs > 1:
                artifact /= f"run_{idx}"
            commands.append({
                "role": role,
                "index": idx,
                "artifact": str(artifact),
                "cwd": task.base_paths[0] if role == "base" else task.transplant_path,
                "extra_env": _role_env(task, role),
                "argv": _expand_cmd(raw, task, role, artifact, idx),
            })

    status, message, metrics, symptom = "fail", "", {}, {}
    try:
        for cmd in commands:
            role_dir = attempt_dir / "artifacts" / cmd["role"]
            for rel in expect.get(cmd["role"], []):
                safe_artifact(Path(cmd["artifact"]), rel, anchor=role_dir)

        if args.check_id == "registration":
            static = run_static_registration_check(task)
            metrics = {"checked_files": static.checked_files, "violations": static.violations,
                       "warnings": static.warnings, "details": static.details}
            if not static.passed:
                status, message = "fail", "; ".join(static.violations)
            elif commands:
                res = _run_commands(task, attempt_dir, commands, timeout)
                metrics["runs"] = res
                _verify_runs_and_artifacts(attempt_dir, commands, res, expect)
                status, message = "pass", "static contract and target runtime smoke passed"
            else:
                status, message = "pass", "static contract passed (no runtime smoke command supplied)"

        elif args.check_id == "inputs":
            if {c["role"] for c in commands} != {"base", "target"}:
                status, message = "not_run", "both --base-cmd and --target-cmd are required for inputs check"
            else:
                res = _run_commands(task, attempt_dir, commands, timeout)
                metrics["runs"] = res
                _verify_runs_and_artifacts(attempt_dir, commands, res, expect)
                art = attempt_dir / "artifacts"
                b_name = (expect["base"] or ["checksums.json"])[0]
                t_name = (expect["target"] or ["checksums.json"])[0]
                base_map = read_json(safe_artifact(art / "base", b_name, anchor=art / "base"))
                target_map = read_json(safe_artifact(art / "target", t_name, anchor=art / "target"))
                if not isinstance(base_map, dict) or not isinstance(target_map, dict) or not base_map or not target_map:
                    raise ValueError("inputs checksum artifact is empty or invalid JSON object")
                mismatches = sorted(
                    k for k in set(base_map) | set(target_map)
                    if k not in base_map or k not in target_map or base_map[k] != target_map[k]
                )
                if mismatches:
                    status, message = "fail", f"input checksum mismatch on {len(mismatches)} keys"
                    symptom = {"suggested_rule": "rules/01", "first_divergent_key": mismatches[0]}
                else:
                    status, message = "pass", f"inputs checksum matched across {len(base_map)} keys"
                metrics.update(matched=not mismatches, mismatches=mismatches)

        elif args.check_id == "train_loss":
            if {c["role"] for c in commands} != {"base", "target"}:
                status, message = "not_run", "both --base-cmd and --target-cmd are required for train_loss check"
            else:
                res = _run_commands(task, attempt_dir, commands, timeout)
                metrics["runs"] = res
                _verify_runs_and_artifacts(attempt_dir, commands, res, expect)
                for cmd in commands:
                    if not has_metrics_artifact(Path(cmd["artifact"])):
                        raise ValueError(f"missing metrics.json or events.out.tfevents.* in {cmd['artifact']}")
                art = attempt_dir / "artifacts"
                base_series = load_run_series(art / "base", task.base_env)
                target_series = load_run_series(art / "target", task.target_env)
                inp = latest_attempt(root, "inputs")
                inputs_ok = bool(inp.receipt and inp.receipt.status == "pass"
                                 and inp.receipt.base_clean and inp.receipt.transplant_fingerprint == pre_fp)
                req_channels = [spec.total_loss_channel, *spec.subloss_channels, *spec.grad_channels]
                verdict = compare_train_loss_series(
                    base_series, target_series,
                    loss_tol=loss_tol,
                    inputs_already_passed=inputs_ok,
                    expected_runs_per_side=runs_per_side,
                    numerical_mode=spec.numerical_mode,
                    required_steps=list(range(spec.step_origin, spec.step_origin + spec.num_steps)),
                    required_channels=req_channels,
                    step_origin=spec.step_origin,
                )
                status, message, symptom = verdict.status, verdict.summary, verdict.symptom
                metrics.update(verdict.metrics)

        elif args.check_id == "eval":
            if not commands:
                status, message = "not_run", "--target-cmd is required for eval check"
            elif spec.eval_layer in ("checkpoint_smoke", "task_success") and not task.ckpt:
                status, message = "inconclusive", f"eval layer '{spec.eval_layer}' requires a declared --ckpt"
            else:
                res = _run_commands(task, attempt_dir, commands, timeout)
                metrics["runs"] = res
                _verify_runs_and_artifacts(attempt_dir, commands, res, expect)
                target_art = attempt_dir / "artifacts" / "target"
                produced = [
                    p for p in target_art.rglob("*")
                    if p.is_file() and is_path_within(p, target_art) and p.stat().st_size > 0
                ]
                if not produced:
                    raise ValueError("eval produced no non-empty artifact in artifacts/target/")
                status = "pass"
                message = f"eval ({spec.eval_benchmark or 'unspecified'}, layer={spec.eval_layer}) passed"

        write_json(attempt_dir / "artifacts/diff" / f"{args.check_id}.json",
                   {"status": status, "message": message, "metrics": metrics, "symptom": symptom})
    except (OSError, ValueError, TypeError, KeyError) as exc:
        status, message = "fail", str(exc)
        if args.check_id == "inputs":
            symptom = {"suggested_rule": "rules/01", "reason": message}

    base_clean, dirty = check_base_paths_clean(task)
    if not base_clean:
        status = "fail"
        message = f"read-only base_paths mutated: {dirty} | {message}"

    post_fp = compute_tree_fingerprint(task.transplant_path)
    if post_fp != pre_fp:
        status = "fail"
        message = f"transplant_path mutated during check execution | {message}"

    exit_code = 0 if status in ("pass", "not_run") else 1
    receipt = CheckReceipt(
        check_id=args.check_id, attempt=attempt, status=status, exit_code=exit_code,
        transplant_fingerprint=pre_fp, base_clean=base_clean, dirty_base_paths=dirty,
        metrics=metrics, symptom=symptom, hypothesis=args.hypothesis,
        artifacts=_collect_artifacts(attempt_dir), message=message, trust_mode=task.trust_mode,
        plan_digest=plan_digest,
    )
    write_json(attempt_dir / "receipt.json", receipt.to_dict())
    print(f"[{args.check_id} attempt={attempt:03d}] status={status} exit={exit_code} :: {message}")
    if symptom:
        print("  symptom: " + json.dumps(symptom))
    return exit_code


# ---------------------------------------------------------------------------
# Subcommand: report
# ---------------------------------------------------------------------------

def cmd_report(args: argparse.Namespace) -> int:
    summary = generate_audit_report(_absolute(args.run_root))
    verdict = "READY FOR PR" if summary.ready_for_pr else "NOT READY FOR PR"
    print(f"[report] verdict={verdict} base_clean={summary.base_clean} static_ok={summary.static_recheck_passed}")
    for gate in summary.gates:
        print(f"  - {gate.check_id}: {gate.effective_status} :: {gate.message}")
    print(f"  report_md = {summary.report_path}")
    return 0 if summary.ready_for_pr else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare, check, and report LoongForge embodied-model adaptation.")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--model", required=True)
    prep.add_argument("--base-path", dest="base_paths", action="append", required=True)
    prep.add_argument("--transplant-path", required=True)
    prep.add_argument("--landing-dir", default=DEFAULT_LANDING_DIR)
    prep.add_argument("--scope", choices=VALID_SCOPES, default="all")
    prep.add_argument("--base-env", required=True)
    prep.add_argument("--target-env", required=True)
    for name in ("tokenizer", "ckpt", "datasets", "run-root"):
        prep.add_argument("--" + name)
    prep.add_argument("--loss-tol", type=float, help="User override: max pairwise absolute delta for each scalar <= loss_tol")
    prep.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS)
    prep.add_argument("--numerical-mode", choices=("deterministic", "non_deterministic"), default="deterministic")
    prep.add_argument("--step-origin", type=int, default=1)
    prep.add_argument("--num-steps", type=int, default=5)
    prep.add_argument("--total-loss-channel", default="loss")
    prep.add_argument("--loss-channel", action="append", help="Optional subloss tag; repeat for multiple sublosses")
    prep.add_argument("--grad-channel", action="append", help="Required grad norm tag (default: grad_norm)")
    prep.add_argument("--eval-benchmark")
    prep.add_argument("--eval-layer", choices=("mock", "random_init_link_smoke", "checkpoint_smoke", "task_success"), default="checkpoint_smoke")
    prep.set_defaults(func=cmd_prepare)

    check = sub.add_parser("check")
    check.add_argument("check_id", choices=VALID_CHECK_IDS)
    check.add_argument("--run-root", required=True)
    check.add_argument("--base-cmd")
    check.add_argument("--target-cmd")
    check.add_argument("--expect-base", action="append")
    check.add_argument("--expect-target", action="append")
    check.add_argument("--runs-per-side", type=int)
    check.add_argument("--loss-tol", type=float)
    check.add_argument("--timeout", type=int)
    check.add_argument("--hypothesis")
    check.set_defaults(func=cmd_check)

    rep = sub.add_parser("report")
    rep.add_argument("--run-root", required=True)
    rep.set_defaults(func=cmd_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
