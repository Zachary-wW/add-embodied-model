from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from attempts import LatestAttempt, latest_attempt
from env_probe import probe_python_env
from fingerprint import check_base_paths_clean, compute_transplant_fingerprint, compute_tree_fingerprint
from proc_runner import isolated_environment
from schema import CheckReceipt, TaskConfig, is_path_within, read_json, utc_now_iso, write_json


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return 'sha256:' + digest.hexdigest()


def safe_artifact(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or not is_path_within(root / path, root):
        raise ValueError(f'artifact path escape: {relative}')
    return root / path


def artifact_manifest(root: Path) -> dict[str, str]:
    manifest = {}
    for path in sorted(root.rglob('*')):
        relative = str(path.relative_to(root))
        safe_artifact(root, relative)
        if path.is_file():
            manifest[relative] = file_hash(path)
    return manifest


def invocation_identity(invocation: dict[str, Any]) -> dict[str, Any]:
    sources = {}
    environments = []
    for command in invocation.get('commands', []):
        cwd = Path(command['cwd'])
        artifact_root = Path(command['artifact'])
        for token in command['argv']:
            path = Path(token)
            path = path if path.is_absolute() else cwd / path
            if (path.suffix in ('.py', '.sh', '.json', '.yaml', '.yml', '.toml')
                    and not is_path_within(path, artifact_root) and path.is_file()):
                sources[str(path.resolve())] = file_hash(path)
        env = isolated_environment(f"{command['role']}_run{command['index']}",
                                   Path(command['artifact']), command.get('extra_env'))
        environments.append({'role': command['role'], 'index': command['index'], 'value_hashes': {
            key: 'sha256:' + hashlib.sha256(value.encode('utf-8', errors='surrogateescape')).hexdigest()
            for key, value in sorted(env.items())}})
    return {'command_sources': sources, 'command_environments': environments}


def live_snapshot(task: TaskConfig, invocation: dict[str, Any]) -> dict[str, Any]:
    root = Path(task.run_root)
    envs = {}
    for role, executable in (('base', task.base_env), ('target', task.target_env)):
        snapshot = probe_python_env(role, executable)
        if snapshot.probe_error:
            raise ValueError(snapshot.probe_error)
        inputs = [Path(executable), Path(executable).parent.parent / 'pyvenv.cfg']
        envs[role] = {'probe': asdict(snapshot), 'identity_files': {str(p): file_hash(p) for p in inputs if p.is_file()}}
    assets = {}
    for label in ('tokenizer', 'ckpt', 'datasets'):
        raw = getattr(task, label)
        if raw:
            path = Path(raw)
            if not path.exists():
                raise ValueError(f'declared asset disappeared: {label}')
            # Identity/config evidence, not a hash of large weights or dataset contents.
            assets[label] = {'path': str(path.resolve()), 'configs': {
                name: file_hash(path / name) for name in ('config.json', 'processor_config.json', 'tokenizer_config.json', 'dataset_statistics.json')
                if (path / name).is_file()}}
    return {'task': file_hash(root / 'task.json'), 'plan': file_hash(root / 'check-plan.json'),
            'environment_files': {role: file_hash(root / 'env' / f'{role}-env.json') for role in ('base', 'target')},
            'environment_live': envs,
            'target_code': compute_transplant_fingerprint(task.transplant_path),
            'base_code': {os.path.realpath(p): compute_tree_fingerprint(p) for p in task.base_paths},
            'assets': assets, **invocation_identity(invocation)}


@dataclass
class CheckContext:
    task: TaskConfig
    check_id: str
    attempt: int
    attempt_dir: Path
    invocation: dict[str, Any]
    start: dict[str, Any]
    repair_round: int | None = None

    @classmethod
    def begin(cls, task: TaskConfig, check_id: str, attempt: int, attempt_dir: Path,
              invocation: dict[str, Any], repair_round: int | None = None) -> CheckContext:
        write_json(attempt_dir / 'invocation.json', invocation)
        start = live_snapshot(task, invocation)
        write_json(attempt_dir / 'context.json', {'task_id': task.task_id, 'preparation_id': task.preparation_id,
                   'check_id': check_id, 'attempt': attempt, 'started_at': utc_now_iso(),
                   'invocation_hash': file_hash(attempt_dir / 'invocation.json'), 'start': start, 'repair_round': repair_round})
        return cls(task, check_id, attempt, attempt_dir, invocation, start, repair_round)

    def finalize(self, status: str, message: str, metrics: dict[str, Any] | None = None,
                 symptom: dict[str, Any] | None = None, hypothesis: str | None = None) -> int:
        try:
            end = live_snapshot(self.task, self.invocation)
        except (OSError, ValueError) as exc:
            end = {'target_code': compute_transplant_fingerprint(self.task.transplant_path), 'snapshot_error': str(exc)}
        base_clean, dirty = check_base_paths_clean(self.task)
        if not base_clean:
            status, message = 'fail', f'read-only base_paths mutated: {dirty} | {message}'
        elif self.start != end:
            status, message = 'fail', 'check context changed during execution (code/BASE/task/plan/environment/command source) | ' + message
        try:
            manifest = artifact_manifest(self.attempt_dir / 'artifacts')
        except (OSError, ValueError) as exc:
            status, message, manifest = 'fail', str(exc), {}
        binding = {'version': 1, 'task_id': self.task.task_id, 'preparation_id': self.task.preparation_id,
                   'invocation_hash': file_hash(self.attempt_dir / 'invocation.json'),
                   'context_hash': file_hash(self.attempt_dir / 'context.json'), 'start': self.start, 'end': end,
                   'artifact_hashes': manifest}
        receipt = CheckReceipt(self.check_id, self.attempt, status, 0 if status == 'pass' or status == 'not_run' else 1,
                               end['target_code'], base_clean, dirty, metrics or {}, symptom or {}, hypothesis,
                               artifacts={role: [p[len(role) + 1:] for p in manifest if p.startswith(role + '/')]
                                          for role in ('base', 'target', 'diff')}, message=message,
                               binding=binding, repair_round=self.repair_round, trust_mode=self.task.trust_mode)
        write_json(self.attempt_dir / 'receipt.json', receipt.to_dict())
        print(f'[{self.check_id} attempt={self.attempt:03d}] status={status} exit={receipt.exit_code} :: {message}')
        if symptom:
            print('  symptom: ' + json.dumps(symptom))
        return receipt.exit_code


@dataclass
class Eligibility:
    latest: LatestAttempt
    status: str
    message: str
    receipt: CheckReceipt | None = None


def eligible_receipt(task: TaskConfig, check_id: str, snapshot_cache: dict[str, Any] | None = None) -> Eligibility:
    latest = latest_attempt(Path(task.run_root), check_id)
    if latest.receipt is None:
        return Eligibility(latest, latest.status, 'latest attempt is ' + latest.status)
    try:
        receipt = CheckReceipt.from_dict(latest.receipt)
    except (TypeError, ValueError):
        return Eligibility(latest, 'corrupt', 'latest receipt schema is corrupt')
    binding = receipt.binding
    if not binding or binding.get('version') != 1:
        return Eligibility(latest, 'stale', 'old/unbound receipt is stale', receipt)
    try:
        if binding['task_id'] != task.task_id or binding['preparation_id'] != task.preparation_id:
            raise ValueError('task/preparation identity changed')
        path = latest.path
        assert path is not None
        invocation = read_json(path / 'invocation.json')
        if file_hash(path / 'invocation.json') != binding['invocation_hash'] or file_hash(path / 'context.json') != binding['context_hash']:
            raise ValueError('effective invocation/context changed')
        # Share expensive environment/tree reads within a report, retaining per-command source checks.
        live = live_snapshot(task, invocation) if snapshot_cache is None else cached_snapshot(task, invocation, snapshot_cache)
        if binding['start'] != binding['end'] or binding['end'] != live:
            raise ValueError('task/plan/environment/code/BASE/command identity changed')
        if artifact_manifest(path / 'artifacts') != binding['artifact_hashes']:
            raise ValueError('artifact bytes changed or missing')
        if not receipt.base_clean:
            return Eligibility(latest, 'fail', 'receipt recorded BASE mutation', receipt)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return Eligibility(latest, 'stale', 'STALE: ' + str(exc), receipt)
    return Eligibility(latest, receipt.status, receipt.message, receipt)


def cached_snapshot(task: TaskConfig, invocation: dict[str, Any], cache: dict[str, Any]) -> dict[str, Any]:
    key = json.dumps(invocation, sort_keys=True)
    if key not in cache:
        if not cache:
            cache[key] = live_snapshot(task, invocation)
        else:
            # Code/env/task are shared; invocation source identities are check-specific.
            live = dict(next(iter(cache.values())))
            live.update(invocation_identity(invocation))
            cache[key] = live
    return cache[key]
