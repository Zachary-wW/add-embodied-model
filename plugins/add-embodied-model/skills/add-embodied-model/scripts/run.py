#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from checks import build_invocation, run_check
from env_probe import diff_env_snapshots, probe_python_env
from evidence import CheckContext
from fingerprint import check_base_paths_clean, compute_tree_fingerprint, is_git_repo_root
from report import generate_audit_report
from round_state import reserve_repair
from schema import (DEFAULT_LANDING_DIR, DEFAULT_MAX_ROUNDS, VALID_SCOPES, BaseRepoSnapshot, CheckPlan,
                    CheckSpec, TaskConfig, is_path_within, normalize_model_slug, read_json, record_active_task, write_json)
from task_lookup import private_git_dir, state_dir

VALID_CHECK_IDS = ('registration', 'inputs', 'train_loss', 'eval')


def _looks_like_loongforge(root: Path, landing_dir: str) -> bool:
    landing = root / landing_dir
    return (landing / 'model').is_dir() and ((landing / 'data').is_dir() or (landing / 'train').is_dir())


def _snapshot_repo(path: Path) -> BaseRepoSnapshot:
    real = str(path.resolve())
    snapshot = BaseRepoSnapshot(str(path), real, is_git_repo_root(real), content_fingerprint=compute_tree_fingerprint(real))
    if snapshot.is_git_repo:
        head = subprocess.run(['git', '-C', real, 'rev-parse', 'HEAD'], capture_output=True, text=True)
        snapshot.head_commit = head.stdout.strip() if head.returncode == 0 else None
        status = subprocess.run(['git', '-C', real, 'status', '--porcelain', '-uall'], capture_output=True, text=True)
        snapshot.dirty_files = [line.strip() for line in status.stdout.splitlines() if line.strip()]
    return snapshot


def _build_default_check_plan(task: TaskConfig, args: argparse.Namespace) -> CheckPlan:
    train, evaluation = task.scope in ('all', 'train'), task.scope in ('all', 'eval')
    tolerance = 'override' if task.loss_tol is not None else 'strict'
    return CheckPlan(task.model, task.model_slug, task.scope, tolerance, task.loss_tol, task.max_rounds, checks=[
        CheckSpec('registration', True, True, 'Static contract and scope-specific target runtime build evidence', timeout_sec=120),
        CheckSpec('inputs', train or task.scope == 'data', False, 'Optional Rule 1 checksum diagnostic', timeout_sec=600),
        CheckSpec('train_loss', train, train, 'Dual-env 5-10 step fp32 total/subchannel loss and grad comparison', timeout_sec=1800,
                  tolerance_policy=tolerance, loss_tol=task.loss_tol, numerical_mode=args.numerical_mode,
                  step_origin=args.step_origin, num_steps=args.num_steps, total_loss_channel=args.total_loss_channel,
                  subloss_channels=args.loss_channel or [], grad_channels=args.grad_channel or ['grad_norm']),
        CheckSpec('eval', evaluation, evaluation, 'Selected-framework native records and official-config proof envelope',
                  timeout_sec=1800, eval_benchmark=args.eval_benchmark, eval_layer=args.eval_layer),
    ])


def _absolute(raw: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(raw)))


def cmd_prepare(args: argparse.Namespace) -> int:
    bases = list(dict.fromkeys(str(_absolute(part.strip())) for raw in args.base_paths for part in raw.split(',') if part.strip()))
    target = _absolute(args.transplant_path)
    slug = normalize_model_slug(args.model)
    root = _absolute(args.run_root) if args.run_root else Path('/tmp/add-embodied-model') / slug
    if not bases or any(not Path(path).is_dir() for path in bases) or not target.is_dir():
        raise ValueError('BASE and transplant paths must be existing directories')
    if any(is_path_within(target, path) or is_path_within(path, target) for path in bases):
        raise ValueError('base_path and transplant_path overlap or nest inside each other')
    if not _looks_like_loongforge(target, args.landing_dir) or any(_looks_like_loongforge(Path(path), args.landing_dir) for path in bases):
        raise ValueError('suspected base_paths / transplant_path role swap or invalid target')
    if any(is_path_within(root, path) or is_path_within(state_dir(), path) for path in bases):
        raise ValueError('run_root and state_dir must be outside all read-only base_paths')
    git_dir = private_git_dir(target)
    if git_dir and any(is_path_within(git_dir, path) for path in bases):
        raise ValueError('refusing task pointer git-dir inside BASE')
    base_py, target_py = str(_absolute(args.base_env)), str(_absolute(args.target_env))
    if base_py == target_py:
        raise ValueError('base_env and target_env must be isolated interpreters')
    for label, path in (('base_env', base_py), ('target_env', target_py)):
        if not os.path.isfile(path) or not os.access(path, os.X_OK):
            raise ValueError(f'{label} is not an executable Python interpreter: {path}')
    base_env, target_env = probe_python_env('base', base_py), probe_python_env('target', target_py)
    if base_env.probe_error or target_env.probe_error:
        raise ValueError(base_env.probe_error or target_env.probe_error)
    if os.path.realpath(base_env.sys_prefix or '') == os.path.realpath(target_env.sys_prefix or ''):
        raise ValueError('base_env and target_env share the same Python environment prefix')
    assets = {}
    for name in ('tokenizer', 'ckpt', 'datasets'):
        raw = getattr(args, name)
        if raw is not None and not _absolute(raw).exists():
            raise ValueError(f'declared {name} path does not exist: {raw}')
        assets[name] = str(_absolute(raw)) if raw is not None else None
    if args.max_rounds < 1:
        raise ValueError('--max-rounds must be >= 1')
    if args.loss_tol is not None and (not math.isfinite(args.loss_tol) or args.loss_tol <= 0):
        raise ValueError('--loss-tol must be a finite number > 0')
    if not 5 <= args.num_steps <= 10:
        raise ValueError('--num-steps must be 5-10 for train_loss acceptance')
    if args.step_origin < 0:
        raise ValueError('--step-origin must be >= 0')
    old = TaskConfig.from_dict(read_json(root / 'task.json')) if (root / 'task.json').is_file() else None
    if old and (old.transplant_path != str(target) or old.base_paths != bases or old.model_slug != slug):
        raise ValueError('run_root belongs to another task; choose a unique run_root')
    if old and not check_base_paths_clean(old)[0]:
        raise ValueError('BASE mutated since prepare; re-prepare cannot replace its content baseline')
    task = TaskConfig(args.model, slug, bases, str(target), args.landing_dir.strip('/'), args.scope,
                      base_py, target_py, str(root), **assets, loss_tol=args.loss_tol, max_rounds=args.max_rounds,
                      base_repo_snapshots=old.base_repo_snapshots if old else [_snapshot_repo(Path(p)) for p in bases])
    if old:
        task.task_id = old.task_id
    root.mkdir(parents=True, exist_ok=True)
    (root / 'checks').mkdir(exist_ok=True)
    write_json(root / 'task.json', task.to_dict())
    write_json(root / 'check-plan.json', _build_default_check_plan(task, args).to_dict())
    write_json(root / 'env/base-env.json', asdict(base_env))
    write_json(root / 'env/target-env.json', {**asdict(target_env), 'env_diff': diff_env_snapshots(base_env, target_env)})
    if not (root / 'pids.json').exists():
        write_json(root / 'pids.json', {'runs': []})
    record_active_task(task)
    print(f'model = {task.model} ({task.model_slug})\nbase_paths (RO) = {", ".join(bases)}\ntransplant_path = {target}\n'
          f'landing_dir = {task.landing_dir}\nscope = {task.scope}\nbase_env = {base_py}\ntarget_env = {target_py}\n'
          f'run_root = {root}\nnumerical_mode = {args.numerical_mode}\nmax_rounds = {task.max_rounds}')
    return 0


def _next_attempt_dir(root: Path, check_id: str) -> tuple[int, Path]:
    directory = root / 'checks' / check_id
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        numbers = [int(p.name) for p in directory.iterdir() if p.is_dir() and p.name.isdigit()]
        number = max(numbers, default=0) + 1
        path = directory / f'{number:03d}'
        try:
            path.mkdir()
            break
        except FileExistsError:
            continue
    for role in ('base', 'target', 'diff'):
        (path / 'artifacts' / role).mkdir(parents=True)
    return number, path


def cmd_check(args: argparse.Namespace) -> int:
    root = _absolute(args.run_root)
    task = TaskConfig.from_dict(read_json(root / 'task.json'))
    if Path(task.run_root).resolve() != root.resolve():
        raise ValueError('task run_root identity mismatch')
    plan = CheckPlan.from_dict(read_json(root / 'check-plan.json'))
    spec = plan.get_check(args.check_id)
    if spec is None:
        raise ValueError('unknown check id')
    if args.reserve_repair:
        if args.check_id != 'train_loss' or args.repair_round is not None or args.base_cmd or args.target_cmd:
            raise ValueError('--reserve-repair is a train_loss reservation only; do not supply execution commands')
        number = reserve_repair(task, args.hypothesis)
        print(f'reserved repair round {number}; patch one variable, then check train_loss --repair-round {number}')
        return 0
    if args.repair_round is not None and args.check_id != 'train_loss':
        raise ValueError('--repair-round is only for train_loss')
    if spec.check_id == 'train_loss' and not 5 <= spec.num_steps <= 10:
        raise ValueError('frozen train_loss window must be 5-10 steps')
    number, path = _next_attempt_dir(root, args.check_id)
    invocation = build_invocation(task, spec, args, path)
    context = CheckContext.begin(task, args.check_id, number, path, invocation, args.repair_round)
    return run_check(context, spec, args)


def cmd_report(args: argparse.Namespace) -> int:
    summary = generate_audit_report(_absolute(args.run_root))
    print(f'[report] verdict={"READY FOR PR" if summary.ready_for_pr else "NOT READY FOR PR"} base_clean={summary.base_clean} static_ok={summary.static_recheck_passed}')
    for gate in summary.gates:
        print(f'  - {gate.check_id}: {gate.effective_status} :: {gate.message}')
    print(f'  report_md = {summary.report_path}')
    return 0 if summary.ready_for_pr else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Prepare, check, and report locally bound embodied-model evidence.')
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--model', required=True)
    prep.add_argument('--base-path', dest='base_paths', action='append', required=True)
    prep.add_argument('--transplant-path', required=True)
    prep.add_argument('--landing-dir', default=DEFAULT_LANDING_DIR)
    prep.add_argument('--scope', choices=VALID_SCOPES, default='all')
    prep.add_argument('--base-env', required=True)
    prep.add_argument('--target-env', required=True)
    for name in ('tokenizer', 'ckpt', 'datasets', 'run-root'):
        prep.add_argument('--' + name)
    prep.add_argument('--loss-tol', type=float, help='Maximum pairwise absolute delta for EACH required scalar across repeats, including grad norms')
    prep.add_argument('--max-rounds', type=int, default=DEFAULT_MAX_ROUNDS)
    prep.add_argument('--numerical-mode', choices=('deterministic', 'non_deterministic'), default='deterministic')
    prep.add_argument('--step-origin', type=int, default=1, help='Declared first logged training step, not inferred')
    prep.add_argument('--num-steps', type=int, default=5)
    prep.add_argument('--total-loss-channel', default='loss')
    prep.add_argument('--loss-channel', action='append', help='Required subchannel loss tag; repeat for each model loss')
    prep.add_argument('--grad-channel', action='append', help='Required grad norm tag; default grad_norm')
    prep.add_argument('--eval-benchmark')
    prep.add_argument('--eval-layer', choices=('mock', 'random_init_link_smoke', 'checkpoint_smoke', 'task_success'), default='checkpoint_smoke')
    prep.set_defaults(func=cmd_prepare)
    check = sub.add_parser('check')
    check.add_argument('check_id', choices=VALID_CHECK_IDS)
    check.add_argument('--run-root', required=True)
    check.add_argument('--base-cmd')
    check.add_argument('--target-cmd')
    check.add_argument('--expect-base', action='append')
    check.add_argument('--expect-target', action='append')
    check.add_argument('--runs-per-side', type=int)
    check.add_argument('--loss-tol', type=float, help='Explicit maximum pairwise absolute scalar delta, not relative/mean tolerance')
    check.add_argument('--timeout', type=int)
    check.add_argument('--hypothesis')
    check.add_argument('--reserve-repair', action='store_true', help='Reserve budget BEFORE a target patch; no command executes')
    check.add_argument('--repair-round', type=int, help='Check a previously reserved repair, including after interruption')
    check.set_defaults(func=cmd_check)
    report = sub.add_parser('report')
    report.add_argument('--run-root', required=True)
    report.set_defaults(func=cmd_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
