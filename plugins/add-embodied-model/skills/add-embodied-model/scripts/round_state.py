from __future__ import annotations

import fcntl
from contextlib import contextmanager
from pathlib import Path

from fingerprint import compute_transplant_fingerprint
from schema import TaskConfig, read_json, utc_now_iso, write_json


@contextmanager
def locked_ledger(task: TaskConfig):
    root = Path(task.run_root)
    with (root / 'rounds.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        path = root / 'rounds.json'
        data = read_json(path) if path.is_file() else {'task_id': task.task_id, 'max_rounds': task.max_rounds, 'baseline_fingerprint': None, 'last_checked_fingerprint': None, 'rounds': []}
        if data['task_id'] != task.task_id:
            raise ValueError('repair ledger belongs to another task; use a new run_root')
        yield data
        write_json(path, data)


def reserve_repair(task: TaskConfig, hypothesis: str | None) -> int:
    if not hypothesis or not hypothesis.strip():
        raise ValueError('--reserve-repair requires a single-variable --hypothesis')
    with locked_ledger(task) as data:
        if data['baseline_fingerprint'] is None:
            raise ValueError('run a baseline train_loss check before reserving a repair')
        if any(r['state'] in ('reserved', 'checking') for r in data['rounds']):
            raise ValueError('a repair is already reserved or interrupted; check that round first')
        number = len(data['rounds']) + 1
        budget = min(task.max_rounds, data.get('max_rounds', task.max_rounds))
        if number > budget:
            raise ValueError(f'repair budget exhausted: cannot reserve round {number}, max_rounds={budget}')
        fingerprint = compute_transplant_fingerprint(task.transplant_path)
        if fingerprint != data['last_checked_fingerprint']:
            raise ValueError('unreserved post-baseline code change; reserve BEFORE patching')
        data['rounds'].append({'round': number, 'hypothesis': hypothesis.strip(), 'pre_patch_fingerprint': fingerprint,
                               'reserved_at': utc_now_iso(), 'state': 'reserved', 'attempts': []})
    return number


def begin_measurement(task: TaskConfig, repair_round: int | None, attempt: int, fingerprint: str) -> str | None:
    with locked_ledger(task) as data:
        if data['baseline_fingerprint'] is None:
            if repair_round is not None:
                raise ValueError('no baseline exists for a repair')
            data['baseline_fingerprint'] = fingerprint
            data['last_checked_fingerprint'] = fingerprint
        if repair_round is None:
            if fingerprint != data['last_checked_fingerprint']:
                raise ValueError('unreserved post-baseline code change cannot be accepted as diagnostic/repeat evidence')
            if any(r['state'] in ('reserved', 'checking') for r in data['rounds']):
                raise ValueError('reserved/interrupted repair requires --repair-round')
            return
        matches = [r for r in data['rounds'] if r['round'] == repair_round]
        if not matches or matches[0]['state'] not in ('reserved', 'checking'):
            raise ValueError('repair round was not reserved or was already checked')
        row = matches[0]
        row['state'] = 'checking'
        row['attempts'].append(attempt)
        return row['hypothesis']


def finish_measurement(task: TaskConfig, repair_round: int | None, fingerprint: str, status: str, context_stable: bool) -> None:
    with locked_ledger(task) as data:
        if not context_stable:
            return
        data['last_checked_fingerprint'] = fingerprint
        if repair_round is not None:
            row = next(r for r in data['rounds'] if r['round'] == repair_round)
            row.update(state='checked', post_patch_fingerprint=fingerprint, result=status, checked_at=utc_now_iso())


def pending_repairs(run_root: Path) -> list[int]:
    path = run_root / 'rounds.json'
    if not path.is_file():
        return []
    return [r['round'] for r in read_json(path)['rounds'] if r['state'] in ('reserved', 'checking')]
