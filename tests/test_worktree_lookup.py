from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

import test_hooks


class WorktreeLookupTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_hooks.HookContractAndBehaviorTests()
        self.fixture.setUp()
        self.f = self.fixture

    def tearDown(self):
        self.fixture.tearDown()

    def prepare(self, target, base, model, run_root):
        return subprocess.run([
            test_hooks.sys.executable, str(test_hooks.RUN_PY), 'prepare', '--model', model,
            '--base-path', str(base), '--transplant-path', str(target),
            '--base-env', str(self.f.base_py), '--target-env', str(self.f.target_py),
            '--run-root', str(run_root),
        ], env=self.f.base_env, capture_output=True, text=True)

    def session(self, cwd):
        return subprocess.run([str(test_hooks.SESSION_START), 'claude'],
                              input=json.dumps({'cwd': str(cwd)}), env=self.f.base_env,
                              capture_output=True, text=True)

    def test_two_real_worktrees_have_private_pointers_and_scoped_recovery_and_guard(self):
        worktrees = []
        pointers = []
        for letter, base in (('a', self.f.base1), ('b', self.f.base2)):
            target = self.f.root / ('worktree-' + letter)
            subprocess.run(['git', '-C', str(self.f.transplant), 'worktree', 'add',
                            '-b', 'branch-' + letter, str(target)], check=True, capture_output=True)
            run_root = self.f.root / ('run-' + letter)
            proc = self.prepare(target, base, 'model-' + letter, run_root)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((target / '.git').is_file())
            directory = Path(subprocess.check_output(['git', '-C', str(target), 'rev-parse',
                                                     '--absolute-git-dir'], text=True).strip())
            pointer = directory / 'add-embodied-model-active.json'
            self.assertEqual(json.loads(pointer.read_text())['run_root'], str(run_root))
            worktrees.append((letter, target, base))
            pointers.append(pointer)
        self.assertNotEqual(pointers[0], pointers[1])
        registry = json.loads((self.f.state_dir / 'active.json').read_text())
        self.assertEqual(registry['latest']['model'], 'model-b')
        for letter, target, base in worktrees:
            result = self.session(target / 'loongforge/embodied/model')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('model-' + letter, result.stdout)
            self.assertNotIn('model-' + ('b' if letter == 'a' else 'a'), result.stdout)
            blocked = self.f._run_guard({'tool_name': 'Write', 'cwd': str(target),
                                         'tool_input': {'path': str(base / 'blocked.txt')}}, cwd=target)
            self.assertEqual(blocked.returncode, 2, blocked.stderr)
            allowed = self.f._run_guard({'tool_name': 'Write', 'cwd': str(target),
                                         'tool_input': {'path': str(target / 'allowed.txt')}}, cwd=target)
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
        pointers[0].unlink()
        fallback = self.session(worktrees[0][1])
        self.assertIn('model-a', fallback.stdout)
        self.assertNotIn('model-b', fallback.stdout)
        unrelated = self.f.root / 'unrelated-git'
        subprocess.run(['git', 'init', '-q', str(unrelated)], check=True)
        self.assertEqual(self.session(unrelated).stdout, '')

    def test_prepare_refuses_a_private_git_dir_inside_temporary_base(self):
        target = self.f.transplant
        (target / '.git').rename(target / 'old-private-git')
        (target / '.git').write_text('gitdir: ' + str(self.f.base1 / '.git') + '\n')
        run_root = self.f.root / 'rejected-run'
        proc = self.prepare(target, self.f.base1, 'model-a', run_root)
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
        self.assertIn('git-dir inside BASE', proc.stderr)
        self.assertFalse(run_root.exists())
        self.assertFalse((self.f.base1 / '.git/add-embodied-model-active.json').exists())
        status = subprocess.check_output(['git', '-C', str(self.f.base1), 'status', '--porcelain'], text=True)
        self.assertEqual(status, '')


if __name__ == '__main__':
    unittest.main()
