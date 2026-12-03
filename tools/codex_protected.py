#!/usr/bin/env python3
"""Fail-closed Codex native filesystem preflight/launch. Never writes to BASE.

The plugin's Codex manifest has SessionStart only. This wrapper is opt-in; plain
Codex/plugin installation does not establish write protection. Launch occurs
inside the same native sandbox profile tested by the preflight, not outside it.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROFILE = ':workspace'
_PROBE = '''import json,os,sys,tempfile
from pathlib import Path
bases = sys.argv[3:]
target = Path(sys.argv[1])
home = Path(sys.argv[2])
out = {'base_readonly': {path: bool(os.statvfs(path).f_flag & os.ST_RDONLY) for path in bases}, 'target_write': False, 'home_write': False}
try:
    with tempfile.NamedTemporaryFile(prefix='.aem-native-preflight-', dir=target) as probe:
        probe.write(b'CPU native filesystem preflight'); probe.flush()
        out['target_write'] = Path(probe.name).read_bytes() == b'CPU native filesystem preflight'
except OSError as error:
    out['target_error'] = str(error)
try:
    with tempfile.NamedTemporaryFile(prefix='.aem-native-home-', dir=home) as probe:
        probe.write(b'private Codex home'); probe.flush()
        out['home_write'] = Path(probe.name).read_bytes() == b'private Codex home'
except OSError as error:
    out['home_error'] = str(error)
print(json.dumps(out))
'''


def preflight(codex: str, home: Path, target: Path, bases: list[Path]) -> dict:
    env = dict(os.environ, CODEX_HOME=str(home))
    command = [codex, 'sandbox', '--permission-profile', PROFILE, '-C', str(target), '--',
               sys.executable, '-c', _PROBE, str(target), str(home), *map(str, bases)]
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'status': 'BLOCKED', 'command': command, 'error': str(error)}
    record = {'status': 'BLOCKED', 'profile': PROFILE, 'command': command,
              'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr,
              'capabilities': {'declared_hooks': ['SessionStart'], 'plugin_write_guard': False,
                               'native_session_recovery_verified': False}}
    if result.returncode == 0:
        try:
            record['version'] = subprocess.run([codex, '--version'], capture_output=True, text=True, check=False).stdout.strip()
            proof = json.loads(result.stdout)
            record['filesystem'] = proof
            if proof.get('target_write') is True and proof.get('home_write') is True and proof.get('base_readonly') == {str(p): True for p in bases}:
                record['status'] = 'NATIVE_FILESYSTEM_VERIFIED'
            else:
                record['error'] = 'BASE may be writable via ambient roots, or target is not writable. Launch refused.'
        except ValueError:
            record['error'] = 'native sandbox emitted no valid filesystem evidence'
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-json', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--probe-only', action='store_true')
    parser.add_argument('--codex', default=shutil.which('codex'))
    parser.add_argument('codex_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.codex:
        print('BLOCKED: Codex executable is unavailable', file=sys.stderr)
        return 2
    task = json.loads(args.task_json.read_text())
    target = Path(task['transplant_path']).resolve()
    bases = [Path(path).resolve() for path in task['base_paths']]
    root = Path(task['run_root']).resolve()
    evidence = args.evidence.resolve()
    if not bases or not target.is_dir() or any(not base.is_dir() for base in bases):
        parser.error('BASE/target directories must exist')
    if any(target.is_relative_to(base) or base.is_relative_to(target) or root.is_relative_to(base) or evidence.is_relative_to(base) for base in bases):
        parser.error('BASE must be disjoint from target, run_root, and evidence output')
    forwarded = args.codex_args[1:] if args.codex_args[:1] == ['--'] else args.codex_args
    forbidden = ('--config', '-c', '--profile', '-p', '--permission-profile', '-P', '--sandbox', '-s', '--sandbox-state',
                 '--dangerously', '--yolo', '--remote', '--cd', '-C', '--full-auto', '--approve-for-me', '--add-dir',
                 '--enable', '--disable', '--ask-for-approval', '-a', '--worktree', '--ignore-user-config',
                 '--ignore-rules', '--trust')
    if any(token == flag or token.startswith(flag + '=') or
           (flag.startswith('--') and token.startswith(flag)) or
           (flag.startswith('-') and not flag.startswith('--') and token.startswith(flag))
           for token in forwarded for flag in forbidden):
        parser.error('permission/config/cwd/remote overrides are forbidden in protected launch')
    if not args.probe_only and not forwarded:
        parser.error('supply Codex arguments after --, or use --probe-only')
    temp_root = Path('/tmp').resolve()
    if any(temp_root.is_relative_to(base) for base in bases):
        parser.error('Codex private temporary home would be inside BASE; protected launch is unsupported')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='aem-codex-protected-home-', dir=temp_root) as directory:
        home = Path(directory)
        record = preflight(args.codex, home, target, bases)
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(record, indent=2) + '\n')
        print(f"Codex preflight {record['status']}; evidence={evidence}")
        if record['status'] != 'NATIVE_FILESYSTEM_VERIFIED':
            print(record.get('error') or record.get('stderr', ''), file=sys.stderr)
            return 2
        if args.probe_only:
            return 0
        # The outer sandbox enforces the tested filesystem policy for the entire client.
        command = [args.codex, 'sandbox', '--permission-profile', PROFILE, '-C', str(target), '--', args.codex, *forwarded]
        return subprocess.run(command, env=dict(os.environ, CODEX_HOME=str(home)), check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
