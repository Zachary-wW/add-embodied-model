from __future__ import annotations

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path

import test_report

SCRIPTS = test_report.RUN_PY.parent
TB_READER = SCRIPTS.parents[1] / 'precision-alignment/tools/read_tb.py'


class LiveEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_report.ReportCommandTests()
        self.fixture.setUp()
        self.f = self.fixture

    def tearDown(self):
        self.fixture.tearDown()

    def run_cli(self, *args):
        return self.f._run(*args)

    def train(self, *extra, emitter=None):
        emitter = emitter or self.f.emitter
        return self.run_cli('check', 'train_loss', '--run-root', str(self.f.run_root), '--base-cmd',
                            f'{{python}} {emitter} {{artifact_dir}} 1.0', '--target-cmd',
                            f'{{python}} {emitter} {{artifact_dir}} 1.0', *extra)

    def prepare(self, *extra):
        return self.run_cli('prepare', '--model', 'demo-vla', '--scope', 'train', '--base-path', str(self.f.base),
                            '--transplant-path', str(self.f.transplant), '--base-env', str(self.f.base_py),
                            '--target-env', str(self.f.target_py), '--loss-channel', 'action_loss',
                            '--run-root', str(self.f.run_root), *extra)

    def receipt(self, check='train_loss'):
        attempts = sorted((self.f.run_root / 'checks' / check).iterdir())
        return json.loads((attempts[-1] / 'receipt.json').read_text())

    def test_one_step_loss_only_cli_is_not_training_acceptance(self):
        self.assertEqual(self.prepare().returncode, 0)
        script = self.f.root / 'short.py'
        script.write_text("import sys; from pathlib import Path; Path(sys.argv[1], 'metrics.json').write_text('{\"steps\":{\"1\":{\"loss\":1.0}}}')")
        proc = self.train(emitter=script)
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(self.receipt()['status'], 'fail')
        self.assertTrue(self.receipt()['metrics']['omissions'])

    def test_native_cpu_tensorboard_cli_and_authoritative_reader(self):
        if importlib.util.find_spec('tensorboard') is None:
            self.skipTest('CPU TensorBoard is unavailable')
        self.assertEqual(self.prepare().returncode, 0)
        writer = self.f.root / 'native_writer.py'
        writer.write_text('''import sys,time
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
writer = EventFileWriter(sys.argv[1])
delta = float(sys.argv[2])
for step in range(1, 6):
    for tag, value in [('loss', 0.5 + delta), ('action_loss', 0.25), ('grad_norm', 0.75)]:
        writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(value=[Summary.Value(tag=tag, simple_value=value)])))
writer.flush(); writer.close()
''')
        command = ['check', 'train_loss', '--run-root', str(self.f.run_root), '--base-cmd', f'{{python}} {writer} {{artifact_dir}} 0',
                   '--target-cmd', f'{{python}} {writer} {{artifact_dir}} 0']
        proc = self.run_cli(*command)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        receipt = self.receipt()
        self.assertEqual(len(receipt['metrics']['per_step']), 15)
        events = self.f.run_root / 'checks/train_loss/001/artifacts/base'
        reader = subprocess.run([str(self.f.base_py), str(TB_READER), str(events)], capture_output=True, text=True)
        self.assertEqual(reader.returncode, 0, reader.stderr)
        values = {(int(step), tag): float(value) for tag, step, value in (line.split('\t') for line in reader.stdout.splitlines())}
        self.assertEqual(len(values), 15)
        for row in receipt['metrics']['per_step']:
            self.assertEqual(row['base'], values[row['step'], row['channel']])
        command[-1] = f'{{python}} {writer} {{artifact_dir}} 0.0000000596046448'
        different = self.run_cli(*command)
        self.assertEqual(different.returncode, 1, different.stdout + different.stderr)
        self.assertEqual(self.receipt()['symptom']['suggested_rule'], 'rules/01')
        evidence = os.environ.get('AEM_TEST_EVIDENCE_ROOT')
        if evidence:
            root = Path(evidence) / 'cpu-tensorboard'
            shutil.copytree(self.f.run_root, root, dirs_exist_ok=True)
            (root / 'read_tb.stdout').write_text(reader.stdout)
            (root / 'read_tb.stderr').write_text(reader.stderr)
            (root / 'cli.stdout').write_text(proc.stdout + different.stdout)
            shutil.copy2(writer, root / 'native_writer.py')

    def test_current_environment_and_effective_argv_artifacts_are_bound(self):
        self.f._prepare_and_pass_train_scope()
        config = self.f.base_py.parent.parent / 'pyvenv.cfg'
        original = config.read_text()
        config.write_text(original + '# changed current environment identity\n')
        proc = self.run_cli('report', '--run-root', str(self.f.run_root))
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn('stale', proc.stdout)
        config.write_text(original)
        invocation = self.f.run_root / 'checks/train_loss/001/invocation.json'
        data = json.loads(invocation.read_text())
        data['commands'][0]['argv'][-1] = '2.0'
        invocation.write_text(json.dumps(data))
        self.assertEqual(self.run_cli('report', '--run-root', str(self.f.run_root)).returncode, 1)

    def test_ephemeral_shell_env_changes_do_not_stale_valid_receipts(self):
        self.f._prepare_and_pass_train_scope()
        other = self.f.root / 'other-cwd'
        other.mkdir()
        env = dict(self.f.env, PWD=str(other), OLDPWD=str(self.f.root), SHLVL='9', _='/bin/false')
        proc = subprocess.run(
            [sys.executable, str(test_report.RUN_PY), 'report', '--run-root', str(self.f.run_root)],
            cwd=str(other), env=env, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_output_file_arg_inside_artifact_dir_does_not_fail_start_end_stability(self):
        self.assertEqual(self.prepare().returncode, 0)
        writer = self.f.root / 'out_emitter.py'
        writer.write_text(
            "import json,sys; from pathlib import Path; "
            "Path(sys.argv[1]).write_text(json.dumps({'steps':{str(k):{'loss':1.0,'action_loss':0.5,'grad_norm':0.25} for k in range(1,6)}}))"
        )
        proc = self.run_cli(
            'check', 'train_loss', '--run-root', str(self.f.run_root),
            '--base-cmd', f'{{python}} {writer} {{artifact_dir}}/metrics.json',
            '--target-cmd', f'{{python}} {writer} {{artifact_dir}}/metrics.json',
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.receipt()['status'], 'pass')

    def test_legacy_unbound_receipts_and_artifact_escape_never_pass(self):
        self.f._prepare_and_pass_train_scope()
        path = self.f.run_root / 'checks/train_loss/001/receipt.json'
        data = json.loads(path.read_text())
        data.pop('binding')
        path.write_text(json.dumps(data))
        report = self.run_cli('report', '--run-root', str(self.f.run_root))
        self.assertEqual(report.returncode, 1)
        self.assertIn('unbound', report.stdout)
        escape = self.train('--expect-base', '../outside.json')
        self.assertEqual(escape.returncode, 1, escape.stdout + escape.stderr)
        self.assertIn('artifact path escape', escape.stdout)
        artifact = self.f.run_root / 'checks/train_loss/001/artifacts/base'
        (artifact / 'escaped').symlink_to(self.f.base)
        self.assertEqual(self.run_cli('report', '--run-root', str(self.f.run_root)).returncode, 1)

    def test_current_inputs_artifact_is_required_for_rule_2(self):
        self.assertEqual(self.prepare().returncode, 0)
        checksum = self.f.root / 'checksum.py'
        checksum.write_text("import sys; from pathlib import Path; Path(sys.argv[1], 'checksums.json').write_text('{\"step1\":\"abc\"}')")
        proc = self.run_cli('check', 'inputs', '--run-root', str(self.f.run_root), '--base-cmd', f'{{python}} {checksum} {{artifact_dir}}', '--target-cmd', f'{{python}} {checksum} {{artifact_dir}}')
        self.assertEqual(proc.returncode, 0, proc.stdout)
        (self.f.run_root / 'checks/inputs/001/artifacts/base/checksums.json').write_text('{}')
        divergent = self.run_cli('check', 'train_loss', '--run-root', str(self.f.run_root), '--base-cmd', f'{{python}} {self.f.emitter} {{artifact_dir}} 1.0', '--target-cmd', f'{{python}} {self.f.emitter} {{artifact_dir}} 1.5')
        self.assertEqual(divergent.returncode, 1)
        self.assertEqual(self.receipt()['symptom']['suggested_rule'], 'rules/01')

    def test_code_changed_during_check_is_not_a_current_pass_or_new_baseline(self):
        self.assertEqual(self.prepare().returncode, 0)
        script = self.f.root / 'mutating.py'
        script.write_text(f'''import json,sys
from pathlib import Path
if Path.cwd() == Path({str(self.f.transplant)!r}):
    path = Path('loongforge/embodied/model/demo_vla/modeling_demo_vla.py')
    path.write_text(path.read_text() + '# changed during check\\n')
Path(sys.argv[1], 'metrics.json').write_text(json.dumps({{'steps': {{str(k): {{'loss': 1.0, 'action_loss': 1.0, 'grad_norm': 0.5}} for k in range(1,6)}}}}))
''')
        first = self.train(emitter=script)
        self.assertEqual(first.returncode, 1)
        self.assertIn('changed during execution', first.stdout)
        second = self.train()
        self.assertEqual(second.returncode, 1)
        self.assertIn('unreserved', second.stdout)

    def test_initial_dirty_base_is_distinct_from_mutated_since_prepare(self):
        source = self.f.base / 'giga_brain_0/__init__.py'
        source.write_text('X = 2\n')
        self.f._prepare_and_pass_train_scope()
        proc = self.run_cli('report', '--run-root', str(self.f.run_root))
        self.assertEqual(proc.returncode, 0, proc.stdout)
        report = (self.f.run_root / 'report.md').read_text()
        self.assertIn('BASE unchanged since prepare: `YES`', report)
        self.assertIn('Initial Git dirty BASE repositories: `[', report)
        source.write_text('X = 3\n')
        self.assertEqual(self.prepare().returncode, 2)

    def test_interrupt_and_reprepare_do_not_reset_a_reserved_round(self):
        self.f._prepare_and_pass_train_scope(extra_prep=['--max-rounds', '1'])
        reserve = self.run_cli('check', 'train_loss', '--run-root', str(self.f.run_root), '--reserve-repair', '--hypothesis', 'single-variable fixture patch')
        self.assertEqual(reserve.returncode, 0, reserve.stderr)
        model = self.f.transplant / 'loongforge/embodied/model/demo_vla/modeling_demo_vla.py'
        model.write_text(model.read_text() + '# reserved patch\n')
        pauser = self.f.root / 'pauser.py'
        pauser.write_text("import sys,time; from pathlib import Path; Path(sys.argv[1], 'ready').write_text('ready'); time.sleep(10)")
        command = [sys.executable, str(test_report.RUN_PY), 'check', 'train_loss', '--run-root', str(self.f.run_root), '--repair-round', '1',
                   '--base-cmd', f'{{python}} {self.f.emitter} {{artifact_dir}} 1.0', '--target-cmd', f'{{python}} {pauser} {{artifact_dir}}']
        worker = subprocess.Popen(command, env=self.f.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            ready = self.f.run_root / 'checks/train_loss/002/artifacts/target/ready'
            deadline = time.monotonic() + 5
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(ready.exists(), 'target process did not reach the controlled interruption')
            worker.send_signal(signal.SIGINT)
            worker.communicate(timeout=10)
        finally:
            if worker.poll() is None:
                worker.send_signal(signal.SIGINT)
                worker.communicate(timeout=10)
        report = self.run_cli('report', '--run-root', str(self.f.run_root))
        self.assertEqual(report.returncode, 1)
        self.assertIn('pending', report.stdout)
        self.assertEqual(self.prepare('--max-rounds', '1').returncode, 0)
        ledger = json.loads((self.f.run_root / 'rounds.json').read_text())
        self.assertEqual(len(ledger['rounds']), 1)
        self.assertEqual(ledger['rounds'][0]['state'], 'checking')
        self.assertEqual(self.train('--repair-round', '1').returncode, 0)
        self.assertEqual(self.receipt()['hypothesis'], 'single-variable fixture patch')
        rejected = self.run_cli('check', 'train_loss', '--run-root', str(self.f.run_root), '--reserve-repair', '--hypothesis', 'repair two')
        self.assertEqual(rejected.returncode, 2)
        self.assertIn('budget exhausted', rejected.stderr)

    def test_round_eleven_is_rejected_before_any_patch(self):
        self.assertEqual(self.prepare().returncode, 0)
        self.assertEqual(self.train().returncode, 0)
        model = self.f.transplant / 'loongforge/embodied/model/demo_vla/modeling_demo_vla.py'
        for number in range(1, 11):
            reserve = self.run_cli('check', 'train_loss', '--run-root', str(self.f.run_root), '--reserve-repair', '--hypothesis', f'fixture patch {number}')
            self.assertEqual(reserve.returncode, 0, reserve.stderr)
            model.write_text(model.read_text() + f'# repair {number}\n')
            proc = self.train('--repair-round', str(number))
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.prepare().returncode, 0)
        rejected = self.run_cli('check', 'train_loss', '--run-root', str(self.f.run_root), '--reserve-repair', '--hypothesis', 'repair eleven')
        self.assertEqual(rejected.returncode, 2)
        self.assertIn('cannot reserve round 11, max_rounds=10', rejected.stderr)
        self.assertEqual(len(json.loads((self.f.run_root / 'rounds.json').read_text())['rounds']), 10)


if __name__ == '__main__':
    unittest.main()
