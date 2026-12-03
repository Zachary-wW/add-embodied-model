from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any

from check_registration import run_static_registration_check
from check_train_loss import compare_train_loss_series, has_metrics_artifact, load_run_series
from evidence import CheckContext, eligible_receipt, safe_artifact
from proc_runner import run_isolated_subprocess
from proof_adapters import validate_build_proof, validate_eval_proof
from round_state import begin_measurement, finish_measurement
from schema import CheckSpec, TaskConfig, read_json, write_json


def expand_command(raw: str | list[str], task: TaskConfig, role: str, artifact: Path, index: int) -> list[str]:
    replacements = {'python': task.base_env if role == 'base' else task.target_env, 'artifact_dir': str(artifact),
                    'run_idx': str(index), 'run_root': task.run_root, 'transplant_path': task.transplant_path,
                    'base_path': task.base_paths[0], 'model': task.model, 'model_slug': task.model_slug}
    tokens = shlex.split(raw) if isinstance(raw, str) else raw
    argv = []
    for token in tokens:
        for key, value in replacements.items():
            token = token.replace('{' + key + '}', value)
        argv.append(token)
    return argv


def build_invocation(task: TaskConfig, spec: CheckSpec, args: argparse.Namespace, attempt_dir: Path) -> dict[str, Any]:
    commands = []
    runs = args.runs_per_side if args.runs_per_side is not None else spec.runs_per_side
    if runs < 1:
        raise ValueError('--runs-per-side must be >= 1')
    timeout = args.timeout if args.timeout is not None else spec.timeout_sec
    if timeout < 1:
        raise ValueError('--timeout must be >= 1')
    for index in range(1, (runs if spec.check_id == 'train_loss' else 1) + 1):
        for role, raw in (('base', args.base_cmd or spec.base_cmd), ('target', args.target_cmd or spec.target_cmd)):
            if not raw or (role == 'base' and spec.check_id not in ('inputs', 'train_loss')):
                continue
            artifact = attempt_dir / 'artifacts' / role
            if spec.check_id == 'train_loss' and runs > 1:
                artifact /= f'run_{index}'
            extra_env = {'ADD_EMBODIED_MODEL_TASK_ID': task.task_id, 'ADD_EMBODIED_MODEL_CHECK_ID': spec.check_id,
                         'ADD_EMBODIED_MODEL_ATTEMPT': str(int(attempt_dir.name)), 'ADD_EMBODIED_MODEL_SCOPE': task.scope,
                         'ADD_EMBODIED_MODEL_MODEL_SLUG': task.model_slug}
            if role == 'target':
                extra_env['PYTHONPATH'] = task.transplant_path
            commands.append({'role': role, 'index': index, 'artifact': str(artifact), 'extra_env': extra_env,
                             'cwd': task.base_paths[0] if role == 'base' else task.transplant_path,
                             'argv': expand_command(raw, task, role, artifact, index)})
    return {'check_id': spec.check_id, 'commands': commands, 'timeout_sec': timeout, 'runs_per_side': runs,
            'loss_tol': args.loss_tol if args.loss_tol is not None else task.loss_tol,
            'expect_base': args.expect_base or spec.expected_base_artifacts,
            'expect_target': args.expect_target or spec.expected_target_artifacts,
            'numerical_mode': spec.numerical_mode, 'step_origin': spec.step_origin, 'num_steps': spec.num_steps,
            'required_channels': [spec.total_loss_channel, *spec.subloss_channels, *spec.grad_channels],
            'repair_round': args.repair_round, 'hypothesis': args.hypothesis}


def _execute(context: CheckContext) -> list[dict[str, Any]]:
    results = []
    for command in context.invocation['commands']:
        result = run_isolated_subprocess(role=f"{command['role']}_run{command['index']}", cmd=command['argv'],
                    cwd=command['cwd'], artifact_dir=Path(command['artifact']), log_dir=context.attempt_dir,
                    run_root=Path(context.task.run_root), timeout_sec=context.invocation['timeout_sec'], extra_env=command['extra_env'])
        results.append({'role': command['role'], 'index': command['index'], 'returncode': result.returncode,
                        'timed_out': result.timed_out, 'duration_sec': result.duration_sec, 'argv': result.cmd})
        if result.returncode != 0:
            break
    return results


def _require_artifacts(context: CheckContext, results: list[dict[str, Any]]) -> None:
    if any(result['returncode'] != 0 for result in results):
        raise ValueError('check command failed: ' + str(results[-1]))
    for command in context.invocation['commands']:
        root = Path(command['artifact'])
        for relative in context.invocation['expect_' + command['role']]:
            path = safe_artifact(root, relative)
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError('missing declared artifacts despite exit 0: ' + relative)


def run_check(context: CheckContext, spec: CheckSpec, args: argparse.Namespace) -> int:
    hypothesis = args.hypothesis
    measurement_started = False
    status, message, metrics, symptom = 'fail', '', {}, {}
    try:
        if context.check_id == 'train_loss' and {cmd['role'] for cmd in context.invocation['commands']} == {'base', 'target'}:
            reserved_hypothesis = begin_measurement(context.task, args.repair_round, context.attempt, context.start['target_code'])
            if reserved_hypothesis:
                hypothesis = reserved_hypothesis
            measurement_started = True
        if context.check_id == 'registration':
            static = run_static_registration_check(context.task)
            metrics = {'checked_files': static.checked_files, 'violations': static.violations,
                       'warnings': static.warnings, 'details': static.details}
            if not static.passed:
                status, message = 'fail', '; '.join(static.violations)
            elif not context.invocation['commands']:
                status, message = 'inconclusive', 'static-only registration; no target runtime build command'
            else:
                results = _execute(context)
                _require_artifacts(context, results)
                status, message, proof = validate_build_proof(context)
                metrics.update(smoke=results, build_proof=proof)
        elif not context.invocation['commands'] or (context.check_id in ('inputs', 'train_loss') and
                {cmd['role'] for cmd in context.invocation['commands']} != {'base', 'target'}):
            status, message = 'not_run', 'check commands not configured for the required sides'
        else:
            # Reject path escapes before executing a command, even if the file already exists.
            for command in context.invocation['commands']:
                for relative in context.invocation['expect_' + command['role']]:
                    safe_artifact(Path(command['artifact']), relative)
            results = _execute(context)
            metrics['runs'] = results
            _require_artifacts(context, results)
            root = context.attempt_dir / 'artifacts'
            if context.check_id == 'inputs':
                b_name = (context.invocation['expect_base'] or ['checksums.json'])[0]
                t_name = (context.invocation['expect_target'] or ['checksums.json'])[0]
                base = read_json(safe_artifact(root / 'base', b_name))
                target = read_json(safe_artifact(root / 'target', t_name))
                if not isinstance(base, dict) or not isinstance(target, dict) or not base or not target:
                    raise ValueError('inputs checksum artifact is empty or invalid')
                mismatches = [key for key in set(base) | set(target) if base.get(key) != target.get(key)]
                status = 'fail' if mismatches else 'pass'
                message = 'input checksum mismatch' if mismatches else f'inputs checksum matched across {len(base)} keys'
                metrics.update(matched=not mismatches, mismatches=sorted(mismatches))
                if mismatches:
                    symptom = {'suggested_rule': 'rules/01', 'first_divergent_key': sorted(mismatches)[0]}
            elif context.check_id == 'train_loss':
                for command in context.invocation['commands']:
                    if not has_metrics_artifact(Path(command['artifact'])):
                        raise ValueError('missing declared artifacts: metrics.json or native events')
                base = load_run_series(root / 'base', context.task.base_env)
                target = load_run_series(root / 'target', context.task.target_env)
                inputs = eligible_receipt(context.task, 'inputs')
                verdict = compare_train_loss_series(base, target, loss_tol=context.invocation['loss_tol'],
                           inputs_already_passed=inputs.status == 'pass', expected_runs_per_side=context.invocation['runs_per_side'],
                           numerical_mode=spec.numerical_mode, required_steps=list(range(spec.step_origin, spec.step_origin + spec.num_steps)),
                           required_channels=context.invocation['required_channels'], step_origin=spec.step_origin)
                status, message, symptom = verdict.status, verdict.summary, verdict.symptom
                metrics.update(verdict.metrics)
                if status == 'pass' and (not spec.subloss_channels or not spec.grad_channels):
                    status, message = 'inconclusive', 'train acceptance lacks a frozen subloss/grad channel declaration'
            elif context.check_id == 'eval':
                results_name = (context.invocation['expect_target'] or ['results.jsonl'])[0]
                status, message, proof = validate_eval_proof(context, spec, results_name)
                metrics['eval_proof'] = proof
        write_json(context.attempt_dir / 'artifacts/diff' / (context.check_id + '.json'),
                   {'status': status, 'message': message, 'metrics': metrics, 'symptom': symptom})
    except (OSError, ValueError, TypeError, KeyError) as exc:
        status, message = 'fail', str(exc)
        if context.check_id == 'inputs':
            symptom = {'suggested_rule': 'rules/01', 'reason': message}
    code = context.finalize(status, message, metrics, symptom, hypothesis)
    if measurement_started:
        receipt = read_json(context.attempt_dir / 'receipt.json')
        finish_measurement(context.task, args.repair_round, receipt['transplant_fingerprint'], receipt['status'],
                           receipt['binding']['start'] == receipt['binding']['end'])
    return code
