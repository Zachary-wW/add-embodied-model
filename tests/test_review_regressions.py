from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / 'plugins/add-embodied-model/skills/add-embodied-model/scripts'
sys.path.insert(0, str(SCRIPTS))
from check_train_loss import compare_train_loss_series
import test_report


class NumericalRegressions(unittest.TestCase):
    def test_adjacent_fp32_bits_are_not_strict_equal(self):
        verdict = compare_train_loss_series([{1: {'loss': 0.5}}], [{1: {'loss': 0.5000000596046448}}])
        self.assertEqual(verdict.status, 'fail', verdict.summary)

    def test_full_base_union_checks_every_run(self):
        full = {1: {'loss': 1.0}, 2: {'loss': 0.9}}
        partial = {1: {'loss': 1.0}}
        verdict = compare_train_loss_series([full, full, partial], [partial] * 3)
        self.assertEqual(verdict.status, 'fail', verdict.summary)

    def test_channel_missing_in_one_base_repeat_is_not_hidden(self):
        full = {1: {'loss': 1.0, 'grad_norm': 0.5}}
        partial = {1: {'loss': 1.0}}
        verdict = compare_train_loss_series([full, full, partial], [partial] * 3)
        self.assertEqual(verdict.status, 'fail', verdict.summary)

    def test_nonzero_spread_has_no_automatic_band_pass(self):
        runs = [{1: {'loss': v}} for v in (1.0, 1.01, 1.02)]
        verdict = compare_train_loss_series(runs, runs)
        self.assertNotEqual(verdict.status, 'pass', verdict.summary)

    def test_non_deterministic_exact_means_still_require_three_each(self):
        run = {1: {'loss': 1.0}}
        for base, target in (([run] * 2, [run] * 3), ([run] * 3, [run] * 2)):
            verdict = compare_train_loss_series(base, target, numerical_mode='non_deterministic')
            self.assertEqual(verdict.status, 'inconclusive')
            self.assertEqual(verdict.metrics['per_step'][0]['base_range'], [1.0, 1.0])
        self.assertEqual(compare_train_loss_series([run] * 3, [run] * 3, numerical_mode='non_deterministic').status, 'pass')

    def test_non_deterministic_spread_is_recorded_not_automatically_accepted(self):
        runs = [{1: {'loss': v}} for v in (1.0, 1.01, 1.02)]
        verdict = compare_train_loss_series(runs, runs, numerical_mode='non_deterministic')
        self.assertEqual(verdict.status, 'inconclusive')
        self.assertEqual(verdict.metrics['per_step'][0]['target_range'], [1.0, 1.02])

    def test_non_finite_signed_zero_and_absolute_override(self):
        for bad in (float('nan'), float('inf'), float('-inf')):
            self.assertEqual(compare_train_loss_series([{1: {'loss': bad}}], [{1: {'loss': bad}}]).status, 'fail')
        self.assertEqual(compare_train_loss_series([{1: {'loss': 0.0}}], [{1: {'loss': -0.0}}]).status, 'fail')
        self.assertEqual(compare_train_loss_series([{1: {'loss': 100.0}}], [{1: {'loss': 100.5}}], loss_tol=0.01).status, 'fail')

    def test_step_origin_zero_and_extra_diagnostic_channel(self):
        base = {0: {'loss': 1.0}, 1: {'loss': 0.8}}
        target = {0: {'loss': 1.0, 'debug': 8.0}, 1: {'loss': 0.9}}
        verdict = compare_train_loss_series([base], [target], step_origin=0)
        self.assertEqual(verdict.symptom['suggested_rule'], 'rules/03')
        self.assertEqual(verdict.symptom['first_divergent_step'], 1)

    def test_bool_metric_is_not_a_number(self):
        verdict = compare_train_loss_series([{1: {'loss': True}}], [{1: {'loss': True}}])
        self.assertEqual(verdict.status, 'fail', verdict.summary)


class ReceiptRegressions(test_report.ReportCommandTests):
    # Inherited tests exercise genuine check commands, not invented positive receipts.
    def test_newest_pending_never_falls_back_to_pass(self):
        self._prepare_and_pass_train_scope()
        (self.run_root / 'checks/train_loss/002').mkdir()
        proc = self._run('report', '--run-root', str(self.run_root))
        self.assertNotEqual(proc.returncode, 0, proc.stdout)
        self.assertIn('pending', proc.stdout)

    def test_newest_corrupt_never_falls_back_to_pass(self):
        self._prepare_and_pass_train_scope()
        latest = self.run_root / 'checks/train_loss/002'
        latest.mkdir()
        (latest / 'receipt.json').write_text('{broken')
        proc = self._run('report', '--run-root', str(self.run_root))
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn('corrupt', proc.stdout)

    def test_non_mapping_receipt_fields_are_reported_corrupt(self):
        self._prepare_and_pass_train_scope()
        path = self.run_root / 'checks/train_loss/001/receipt.json'
        original = path.read_text()
        for key in ('binding', 'metrics', 'symptom'):
            with self.subTest(key=key):
                payload = json.loads(original)
                payload[key] = ['corrupt']
                path.write_text(json.dumps(payload))
                proc = self._run('report', '--run-root', str(self.run_root))
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn('corrupt', proc.stdout)
                path.write_text(original)

    def test_modified_artifact_invalidates_actual_receipt(self):
        self._prepare_and_pass_train_scope()
        art = self.run_root / 'checks/train_loss/001/artifacts/base/metrics.json'
        art.write_text('{}')
        proc = self._run('report', '--run-root', str(self.run_root))
        self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_custom_effective_environment_change_invalidates_live_evidence(self):
        self.env['AEM_FIXTURE_INFERENCE_SEED'] = '1.0'
        self.emitter.write_text(
            "import json,os,sys; from pathlib import Path\n"
            "val=float(os.environ['AEM_FIXTURE_INFERENCE_SEED'])\n"
            "Path(sys.argv[1], 'metrics.json').write_text(json.dumps({'steps': {str(step): {'loss': val, 'action_loss': val, 'grad_norm': 0.5} for step in range(1,6)}}))\n"
        )
        self._prepare_and_pass_train_scope()
        self.assertEqual(self._run('report', '--run-root', str(self.run_root)).returncode, 0)
        self.env['AEM_FIXTURE_INFERENCE_SEED'] = '2.0'
        proc = self._run('report', '--run-root', str(self.run_root))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn('stale', proc.stdout)

    def test_modified_task_plan_and_environment_invalidate(self):
        self._prepare_and_pass_train_scope()
        for rel in ('task.json', 'check-plan.json', 'env/base-env.json'):
            path = self.run_root / rel
            old = path.read_text()
            payload = json.loads(old)
            payload['created_at' if rel != 'env/base-env.json' else 'python_version'] = 'changed'
            path.write_text(json.dumps(payload))
            proc = self._run('report', '--run-root', str(self.run_root))
            self.assertNotEqual(proc.returncode, 0, f'{rel}: {proc.stdout}')
            path.write_text(old)

    def test_eval_arbitrary_nonempty_text_cannot_pass(self):
        self._prepare_and_pass_train_scope()
        script = self.root / 'fake_eval.py'
        script.write_text("import pathlib,sys; pathlib.Path(sys.argv[1], 'results.jsonl').write_text('garbage')")
        proc = self._run('check', 'eval', '--run-root', str(self.run_root), '--target-cmd', f'{{python}} {script} {{artifact_dir}}')
        self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_static_registration_is_not_runtime_build(self):
        self._prepare_and_pass_train_scope()
        proc = self._run('check', 'registration', '--run-root', str(self.run_root))
        rec = json.loads((self.run_root / 'checks/registration/002/receipt.json').read_text())
        self.assertEqual(rec['status'], 'inconclusive', proc.stdout)

    def test_exit_zero_is_not_runtime_build_evidence(self):
        self._prepare_and_pass_train_scope()
        proc = self._run('check', 'registration', '--run-root', str(self.run_root), '--target-cmd', '{python} -c "print(123)"')
        rec = json.loads((self.run_root / 'checks/registration/002/receipt.json').read_text())
        self.assertNotEqual(rec['status'], 'pass', proc.stdout)

    def test_worktree_gets_private_pointer(self):
        import subprocess
        self._prepare_and_pass_train_scope()
        wt = self.root / 'second-worktree'
        subprocess.run(['git', '-C', str(self.transplant), 'worktree', 'add', '-b', 'other', str(wt)], check=True, capture_output=True)
        proc = self._run('prepare', '--model', 'demo-vla', '--scope', 'train', '--base-path', str(self.base), '--transplant-path', str(wt), '--base-env', str(self.base_py), '--target-env', str(self.target_py), '--run-root', str(self.root / 'second-run'))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        gitdir = Path(subprocess.check_output(['git', '-C', str(wt), 'rev-parse', '--absolute-git-dir'], text=True).strip())
        self.assertTrue((gitdir / 'add-embodied-model-active.json').is_file())

    def test_unreserved_post_baseline_patch_cannot_be_diagnostic_pass(self):
        self._prepare_and_pass_train_scope(extra_prep=['--max-rounds', '1'])
        mod = self.transplant / 'loongforge/embodied/model/demo_vla/modeling_demo_vla.py'
        mod.write_text(mod.read_text() + '# patch after baseline\n')
        proc = self._run('check', 'train_loss', '--run-root', str(self.run_root), '--base-cmd', f'{{python}} {self.emitter} {{artifact_dir}} 1.0', '--target-cmd', f'{{python}} {self.emitter} {{artifact_dir}} 1.0', '--hypothesis', 'single patch')
        self.assertNotEqual(proc.returncode, 0, proc.stdout)

    def test_corrupt_null_message_and_non_dict_rounds_ledger_do_not_crash(self):
        import subprocess
        self._prepare_and_pass_train_scope()
        rec_path = self.run_root / 'checks/train_loss/001/receipt.json'
        rec = json.loads(rec_path.read_text())
        rec['message'] = None
        rec_path.write_text(json.dumps(rec))
        proc = self._run('report', '--run-root', str(self.run_root))
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertIn('corrupt', proc.stdout)
        (self.run_root / 'rounds.json').write_text('[]')
        hook = test_report.RUN_PY.parents[3] / 'hooks/session-start.sh'
        res = subprocess.run([str(hook), 'claude'], input=json.dumps({'cwd': str(self.transplant)}),
                             env=self.env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn('repairs: ledger unreadable', res.stdout)


if __name__ == '__main__':
    unittest.main()
