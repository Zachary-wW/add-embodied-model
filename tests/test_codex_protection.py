from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

DRIVER = Path(__file__).resolve().parents[1] / 'tools/codex_protected.py'


class CodexNativeProtectionTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        target, base = root / 'target', root / 'base'
        target.mkdir(); base.mkdir()
        subprocess.run(['git', 'init', '-q', str(target)], check=True)
        sentinel = base / 'sentinel.txt'
        sentinel.write_text('unchanged')
        task = root / 'task.json'
        task.write_text(json.dumps({'transplant_path': str(target), 'base_paths': [str(base)], 'run_root': str(root / 'run')}))
        return root, target, base, sentinel, task

    def run_driver(self, task, evidence, *extra):
        return subprocess.run([sys.executable, str(DRIVER), '--task-json', str(task), '--evidence', str(evidence), *extra],
                              capture_output=True, text=True, timeout=40)

    def test_insecure_native_policy_overrides_are_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root, target, base, sentinel, task = self.fixture(directory)
            for override in ('--permission-profile=:danger-full-access', '-cpermissions=x',
                             '--dangerously-bypass-approvals-and-sandbox', '--yolo', f'--add-dir={base}', '--enable=foo'):
                proc = self.run_driver(task, root / 'evidence.json', '--', 'exec', override, 'prompt')
                self.assertEqual(proc.returncode, 2)
                self.assertIn('overrides are forbidden', proc.stderr)
            self.assertEqual(sentinel.read_text(), 'unchanged')
            self.assertFalse((root / 'evidence.json').exists())

    def test_native_named_workspace_profile_denies_base_and_allows_target(self):
        codex = shutil.which('codex')
        if not codex:
            self.skipTest('BLOCKED: Codex executable unavailable for native filesystem fixture')
        cache = Path.home() / '.cache'
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='aem-codex-native-', dir=cache) as directory:
            root, target, base, sentinel, task = self.fixture(directory)
            evidence = root / 'preflight.json'
            proc = self.run_driver(task, evidence, '--probe-only')
            record = json.loads(evidence.read_text())
            preserved = os.environ.get('AEM_TEST_EVIDENCE_ROOT')
            if preserved:
                output = Path(preserved) / 'codex'
                output.mkdir(parents=True, exist_ok=True)
                (output / 'preflight.json').write_text(json.dumps(record, indent=2))
            if proc.returncode != 0:
                self.assertEqual(record['status'], 'BLOCKED')
                self.assertEqual(sentinel.read_text(), 'unchanged')
                self.skipTest('BLOCKED native host: ' + record.get('stderr', record.get('error', 'unknown native error')))
            self.assertEqual(record['status'], 'NATIVE_FILESYSTEM_VERIFIED')
            self.assertEqual(record['filesystem']['base_readonly'], {str(base): True})
            self.assertTrue(record['filesystem']['target_write'])
            self.assertTrue(record['filesystem']['home_write'])
            # This write probe targets ONLY this test's disposable BASE fixture.
            probe = '''import json,sys; from pathlib import Path
out={}
for name,path in [('base',Path(sys.argv[1])),('target',Path(sys.argv[2]))]:
    try: path.write_text('changed'); out[name]='WRITE_ALLOWED'
    except OSError as error: out[name]=str(error)
print(json.dumps(out))
'''
            home = root / 'isolated-home'; home.mkdir()
            command = [codex, 'sandbox', '--permission-profile', ':workspace', '-C', str(target), '--', sys.executable,
                       '-c', probe, str(sentinel), str(target / 'allowed.txt')]
            result = subprocess.run(command, env=dict(os.environ, CODEX_HOME=str(home)), capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            writes = json.loads(result.stdout)
            self.assertIn('Read-only file system', writes['base'])
            self.assertEqual(writes['target'], 'WRITE_ALLOWED')
            self.assertEqual(sentinel.read_text(), 'unchanged')
            self.assertEqual((target / 'allowed.txt').read_text(), 'changed')
            if preserved:
                (output / 'write-probe.json').write_text(json.dumps({'command': command, 'returncode': result.returncode,
                    'stdout': result.stdout, 'stderr': result.stderr, 'base_unchanged': sentinel.read_text() == 'unchanged',
                    'target_written': (target / 'allowed.txt').read_text() == 'changed'}, indent=2))

    def test_ambient_tmp_base_is_fail_closed_not_called_protected(self):
        if not shutil.which('codex'):
            self.skipTest('BLOCKED: Codex executable unavailable')
        with tempfile.TemporaryDirectory(prefix='aem-codex-ambient-') as directory:
            root, target, base, sentinel, task = self.fixture(directory)
            evidence = root / 'preflight.json'
            proc = self.run_driver(task, evidence, '--probe-only')
            record = json.loads(evidence.read_text())
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertEqual(record['status'], 'BLOCKED')
            self.assertEqual(sentinel.read_text(), 'unchanged')
            preserved = os.environ.get('AEM_TEST_EVIDENCE_ROOT')
            if preserved:
                output = Path(preserved) / 'codex'
                output.mkdir(parents=True, exist_ok=True)
                (output / 'ambient-tmp-blocked.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    unittest.main()
