from __future__ import annotations

import json
import unittest
from pathlib import Path

import test_report


class EvalProofTests(unittest.TestCase):
    """CPU mock adapter envelopes over the native LIBERO record shape. No simulator."""
    def setUp(self):
        self.fixture = test_report.ReportCommandTests()
        self.fixture.setUp()
        self.f = self.fixture
        self.source = self.f.transplant / 'loongforge/embodied/eval/orchestrator/runners/libero_runner.py'
        self.source.parent.mkdir(parents=True)
        self.source.write_text('# CPU fixture for the inspected native LIBERO result shape, not a runner\n')
        self.writer = self.f.root / 'mock_eval.py'
        self.writer.write_text('''import hashlib,json,os,sys,time
from pathlib import Path
root = Path(sys.argv[1]); mode = sys.argv[2]
started = time.perf_counter()
class Policy:
    calls = 0
    def predict_action(self):
        self.calls += 1
        return [[0.0] * 7]
policy = Policy(); action = policy.predict_action(); assert len(action[0]) == 7
record = {'benchmark': 'libero', 'task_suite': 'mock', 'task_id': 0, 'task': 'CPU fixture', 'seed': 0,
          'episode_idx': 0, 'episode_id': 'libero/mock/0', 'runtime': 'sim', 'success': 0, 'steps': 1,
          'episode_time_sec': time.perf_counter()-started, 'model_name': 'demo-vla', 'checkpoint': None,
          'avg_inference_latency_ms': (time.perf_counter()-started)*1000, 'failure_reason': 'mock_only',
          'server_metadata': {'model_type': 'demo_vla'}}
if mode == 'wrong_model': record['model_name'] = 'wrong'
if mode == 'wrong_checkpoint': record['checkpoint'] = '/undeclared/checkpoint'
if mode == 'no_rollout': record['steps'] = 0
results = root/'results.jsonl'
results.write_text(json.dumps(record)+'\\n')
if mode == 'garbage': results.write_text('not json')
if mode == 'broken_jsonl': results.write_text(json.dumps(record)+'\\n{broken')
if mode == 'empty': results.write_text('')
fields = ('state_action_layout','normalization','relative_action','action_horizon','execution_horizon','episode_horizon','control_frequency','embodiment_projector','image_preprocessing_views','prompt','sampling_steps','dtype','episode_init_protocol')
config = {key: 'CPU fixture '+key for key in fields}
for name in ('official','effective','checkpoint'):
    value = dict(config)
    if mode == 'mismatch_config' and name == 'effective': value['dtype'] = 'different'
    if mode == 'null_config': value['dtype'] = None
    (root/(name+'.json')).write_text(json.dumps(value))
(root/'summary.json').write_text(json.dumps({'new_records': 0 if mode=='cached' else 1, 'elapsed_sec': time.perf_counter()-started}))
source = Path.cwd()/'loongforge/embodied/eval/orchestrator/runners/libero_runner.py'
sha = lambda path: 'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()
proof = {'schema_version': 1, 'task_id': os.environ['ADD_EMBODIED_MODEL_TASK_ID'], 'check_id': 'eval',
         'attempt': int(os.environ['ADD_EMBODIED_MODEL_ATTEMPT']), 'model_slug': 'demo_vla', 'benchmark':'libero',
         'native_source_hash': sha(source), 'results_hash': sha(results), 'summary_path': 'summary.json',
         'policy_calls': 0 if mode=='zero_policy' else policy.calls, 'layer': 'mock', 'random_init': False,
         'configs': {'official':'official.json','effective':'effective.json','checkpoint':'checkpoint.json'},
         'official_source': {'url':'fixture://CPU-mock-config','artifact':'official.json','hash':sha(root/'official.json')},
         'evidence_kind': 'cpu_mock_no_simulator'}
if mode == 'stale_attempt': proof['attempt'] -= 1
if mode == 'missing_official': proof.pop('official_source')
if mode == 'random_success': proof.update(layer='task_success', random_init=True)
(root/'eval-proof.json').write_text(json.dumps(proof))
''')
        self.prepare('mock')

    def prepare(self, layer):
        proc = self.f._run('prepare', '--model', 'demo-vla', '--scope', 'eval', '--base-path', str(self.f.base),
                           '--transplant-path', str(self.f.transplant), '--base-env', str(self.f.base_py),
                           '--target-env', str(self.f.target_py), '--run-root', str(self.f.run_root),
                           '--eval-benchmark', 'libero', '--eval-layer', layer)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def tearDown(self):
        self.f.tearDown()

    def check(self, mode):
        proc = self.f._run('check', 'eval', '--run-root', str(self.f.run_root), '--target-cmd', f'{{python}} {self.writer} {{artifact_dir}} {mode}')
        attempts = sorted((self.f.run_root / 'checks/eval').iterdir())
        return proc, json.loads((attempts[-1] / 'receipt.json').read_text())

    def test_executed_cpu_mock_envelope_is_labeled_and_bound(self):
        proc, receipt = self.check('valid')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(receipt['metrics']['eval_proof']['layer'], 'mock')
        reg = self.f._run('check', 'registration', '--run-root', str(self.f.run_root), '--target-cmd', f'{{python}} {self.f.build_driver} {{artifact_dir}}')
        self.assertEqual(reg.returncode, 0, reg.stdout + reg.stderr)
        report = self.f._run('report', '--run-root', str(self.f.run_root))
        self.assertEqual(report.returncode, 0, report.stdout + report.stderr)
        text = (self.f.run_root / 'report.md').read_text()
        self.assertIn('Required evidence layer: `mock`', text)
        result = self.f.run_root / 'checks/eval/001/artifacts/target/results.jsonl'
        result.write_text('{}')
        self.assertEqual(self.f._run('report', '--run-root', str(self.f.run_root)).returncode, 1)

    def test_bad_native_record_freshness_identity_and_config_never_pass(self):
        for mode in ('garbage','broken_jsonl','empty','cached','zero_policy','wrong_model','wrong_checkpoint',
                     'stale_attempt','no_rollout','mismatch_config','null_config','missing_official','random_success'):
            with self.subTest(mode=mode):
                proc, receipt = self.check(mode)
                self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
                self.assertNotEqual(receipt['status'], 'pass')
        self.assertEqual(receipt['status'], 'fail')

    def test_mock_is_below_a_checkpoint_smoke_goal(self):
        self.prepare('checkpoint_smoke')
        proc, receipt = self.check('valid')
        self.assertEqual(proc.returncode, 1)
        self.assertIn('below the frozen goal', receipt['message'])

    def test_non_dict_proof_and_summary_json_record_fail_receipts_without_crashing(self):
        bad_build = self.f.root / 'bad_build.py'
        bad_build.write_text("import sys; from pathlib import Path; Path(sys.argv[1], 'build-proof.json').write_text(sys.argv[2])")
        for idx, payload in enumerate(('[]', '{"schema_version":1,"components":[]}'), 1):
            proc = self.f._run('check', 'registration', '--run-root', str(self.f.run_root),
                               '--target-cmd', f'{{python}} {bad_build} {{artifact_dir}} {payload}')
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            rec = json.loads((self.f.run_root / f'checks/registration/{idx:03d}/receipt.json').read_text())
            self.assertEqual(rec['status'], 'fail')
        bad_eval = self.f.root / 'bad_eval.py'
        bad_eval.write_text(
            "import json,sys; from pathlib import Path; r=Path(sys.argv[1]); "
            "(r/'results.jsonl').write_text(json.dumps({'benchmark':'libero'})+'\\n'); "
            "(r/'eval-proof.json').write_text('[]')"
        )
        proc = self.f._run('check', 'eval', '--run-root', str(self.f.run_root), '--target-cmd', f'{{python}} {bad_eval} {{artifact_dir}}')
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        attempts = sorted((self.f.run_root / 'checks/eval').iterdir())
        self.assertEqual(json.loads((attempts[-1] / 'receipt.json').read_text())['status'], 'fail')

    def test_random_init_link_smoke_with_task_ckpt_and_custom_landing_dir(self):
        custom = self.f.transplant / 'custom_root/embodied'
        (custom / 'model/demo_vla').mkdir(parents=True)
        (custom / 'model/demo_vla/modeling_demo_vla.py').write_text('class M: pass\n')
        (custom / 'model/demo_vla/model_configuration_demo_vla.py').write_text('class C: pass\n')
        (custom / 'data').mkdir(parents=True)
        runner = custom / 'eval/orchestrator/runners/libero_runner.py'
        runner.parent.mkdir(parents=True)
        runner.write_text('# custom landing dir runner fixture\n')
        ckpt = self.f.root / 'ckpt_dir'
        ckpt.mkdir()
        run_root = self.f.root / 'custom-eval-run'
        proc = self.f._run('prepare', '--model', 'demo-vla', '--scope', 'eval', '--base-path', str(self.f.base),
                           '--transplant-path', str(self.f.transplant), '--landing-dir', 'custom_root/embodied',
                           '--base-env', str(self.f.base_py), '--target-env', str(self.f.target_py),
                           '--ckpt', str(ckpt), '--run-root', str(run_root),
                           '--eval-benchmark', 'libero', '--eval-layer', 'random_init_link_smoke')
        self.assertEqual(proc.returncode, 0, proc.stderr)
        writer = self.f.root / 'rand_eval.py'
        writer.write_text('''import hashlib,json,os,sys
from pathlib import Path
root = Path(sys.argv[1])
record = {'benchmark':'libero','episode_id':'ep0','runtime':'sim','success':0,'steps':1,'episode_time_sec':0.1,
          'model_name':'demo-vla','checkpoint':None,'avg_inference_latency_ms':1.0,'failure_reason':'smoke','server_metadata':{}}
results = root/'results.jsonl'; results.write_text(json.dumps(record)+'\\n')
fields = ('state_action_layout','normalization','relative_action','action_horizon','execution_horizon','episode_horizon','control_frequency','embodiment_projector','image_preprocessing_views','prompt','sampling_steps','dtype','episode_init_protocol')
cfg = {k: 'v' for k in fields}
for n in ('official','effective','checkpoint'): (root/(n+'.json')).write_text(json.dumps(cfg))
(root/'summary.json').write_text(json.dumps({'new_records': 1, 'elapsed_sec': 0.1}))
sha = lambda p: 'sha256:'+hashlib.sha256(p.read_bytes()).hexdigest()
src = Path.cwd()/'custom_root/embodied/eval/orchestrator/runners/libero_runner.py'
proof = {'schema_version':1,'task_id':os.environ['ADD_EMBODIED_MODEL_TASK_ID'],'check_id':'eval',
         'attempt':int(os.environ['ADD_EMBODIED_MODEL_ATTEMPT']),'model_slug':'demo_vla','benchmark':'libero',
         'native_source_hash':sha(src),'results_hash':sha(results),'summary_path':'summary.json','policy_calls':1,
         'layer':'random_init_link_smoke','random_init':True,
         'configs':{'official':'official.json','effective':'effective.json','checkpoint':'checkpoint.json'},
         'official_source':{'url':'https://example.invalid/official','artifact':'official.json','hash':sha(root/'official.json')}}
(root/'eval-proof.json').write_text(json.dumps(proof))
''')
        proc = self.f._run('check', 'eval', '--run-root', str(run_root), '--target-cmd', f'{{python}} {writer} {{artifact_dir}}')
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        rec = json.loads((run_root / 'checks/eval/001/receipt.json').read_text())
        self.assertEqual(rec['status'], 'pass')


if __name__ == '__main__':
    unittest.main()
