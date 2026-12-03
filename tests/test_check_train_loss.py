from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from fixture_support import complete_steps

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_PY = (
    REPO_ROOT
    / "plugins"
    / "add-embodied-model"
    / "skills"
    / "add-embodied-model"
    / "scripts"
    / "run.py"
)


def _init_git_repo(path: Path, files: dict[str, str]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(path)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Test User"], check=True)
    for rel, content in files.items():
        fp = path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-m", "init"], check=True, capture_output=True)


def _make_python_symlink(dir_path: Path) -> Path:
    bin_dir = dir_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (dir_path / "pyvenv.cfg").write_text(
        f"home = {Path(sys.executable).parent}\ninclude-system-site-packages = true\n",
        encoding="utf-8",
    )
    link = bin_dir / "python"
    link.symlink_to(sys.executable)
    return link


def _write_emitter_script(path: Path, payload_by_run: dict[int, dict[str, object]]) -> Path:
    payload_by_run = {key: complete_steps(payload) for key, payload in payload_by_run.items()}
    code = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"DATA = {json.dumps(payload_by_run)}\n"
        "art = Path(sys.argv[1])\n"
        "run_idx = sys.argv[2] if len(sys.argv) > 2 else '1'\n"
        "art.mkdir(parents=True, exist_ok=True)\n"
        "(art / 'metrics.json').write_text(json.dumps(DATA[run_idx]), encoding='utf-8')\n"
    )
    path.write_text(code, encoding="utf-8")
    return path


class CheckTrainLossAndInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._cls_tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._cls_tmp.name)
        cls.base = cls.root / "giga-brain-0"
        cls.transplant = cls.root / "LoongForge"
        _init_git_repo(cls.base, {"train.py": "print('base')\n"})
        _init_git_repo(
            cls.transplant,
            {
                "loongforge/embodied/model/registry.py": "MODEL_REGISTRY = {}\n",
                "loongforge/embodied/train/config_map.py": "MODEL_SCHEMA = {}\n",
                "loongforge/embodied/data/datasets/dataset_builder.py": "_DATASET_STRATEGY_LOADERS = {}\n",
            },
        )
        cls.base_py = _make_python_symlink(cls.root / "env_base")
        cls.target_py = _make_python_symlink(cls.root / "env_target")
        cls.run_root = cls.root / "run-root"
        cls.env = dict(os.environ)
        cls.env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(cls.root / "state")

        prep = subprocess.run(
            [
                sys.executable,
                str(RUN_PY),
                "prepare",
                "--model",
                "giga-brain0.7",
                "--base-path",
                str(cls.base),
                "--transplant-path",
                str(cls.transplant),
                "--base-env",
                str(cls.base_py),
                "--target-env",
                str(cls.target_py),
                "--loss-channel", "action_loss",
                "--run-root",
                str(cls.run_root),
            ],
            capture_output=True,
            text=True,
            env=cls.env,
            check=False,
        )
        if prep.returncode != 0:
            raise RuntimeError(f"prepare failed in setUpClass: {prep.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._cls_tmp.cleanup()

    def setUp(self) -> None:
        import shutil
        subprocess.run(["git", "-C", str(self.base), "checkout", "--", "."], check=True)
        subprocess.run(["git", "-C", str(self.base), "clean", "-fd"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.transplant), "checkout", "--", "."], check=True)
        subprocess.run(["git", "-C", str(self.transplant), "clean", "-fd"], check=True, capture_output=True)
        checks_dir = self.run_root / "checks"
        if checks_dir.exists():
            shutil.rmtree(checks_dir)
        for name in ('rounds.json', 'rounds.lock'):
            (self.run_root / name).unlink(missing_ok=True)
        pids_file = self.run_root / "pids.json"
        if pids_file.exists():
            pids_file.unlink()

    def tearDown(self) -> None:
        pass

    def _run_check(self, check_id: str, extra: list[str]) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "check", check_id, "--run-root", str(self.run_root), *extra],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        attempts = sorted((self.run_root / "checks" / check_id).iterdir())
        receipt = json.loads((attempts[-1] / "receipt.json").read_text(encoding="utf-8"))
        return proc, receipt

    def test_exact_match_passes_strict_and_records_pids(self) -> None:
        steps = {"steps": {"1": {"loss": 1.25, "grad_norm": 0.5}, "2": {"loss": 1.10, "grad_norm": 0.45}}}
        b_script = _write_emitter_script(self.root / "base_emit.py", {"1": steps})
        t_script = _write_emitter_script(self.root / "target_emit.py", {"1": steps})

        proc, receipt = self._run_check(
            "train_loss",
            [
                "--base-cmd",
                f"{{python}} {b_script} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_script} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(receipt["status"], "pass")
        self.assertEqual(receipt["metrics"]["tolerance_policy"], "strict")
        pids_data = json.loads((self.run_root / "pids.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(pids_data["runs"]), 4)  # start + reaped for base and target

    def test_missing_declared_artifact_fails_despite_exit_zero(self) -> None:
        noop = self.root / "noop.py"
        noop.write_text("print('ok')\n", encoding="utf-8")

        proc, receipt = self._run_check(
            "train_loss",
            [
                "--base-cmd",
                f"{{python}} {noop}",
                "--target-cmd",
                f"{{python}} {noop}",
                "--expect-base",
                "metrics.json",
                "--expect-target",
                "metrics.json",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("missing declared artifacts", str(receipt["message"]))

    def test_step1_divergence_routes_to_rules_01_before_inputs_and_rules_02_after_inputs(self) -> None:
        b_steps = {"steps": {"1": {"loss": 1.2500, "grad_norm": 0.5}, "2": {"loss": 1.1000, "grad_norm": 0.45}}}
        t_steps = {"steps": {"1": {"loss": 1.3100, "grad_norm": 0.5}, "2": {"loss": 1.1800, "grad_norm": 0.45}}}
        b_script = _write_emitter_script(self.root / "b_s1.py", {"1": b_steps})
        t_script = _write_emitter_script(self.root / "t_s1.py", {"1": t_steps})

        proc1, receipt1 = self._run_check(
            "train_loss",
            [
                "--base-cmd",
                f"{{python}} {b_script} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_script} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(proc1.returncode, 0)
        self.assertEqual(receipt1["symptom"]["first_divergent_step"], 1)
        self.assertEqual(receipt1["symptom"]["suggested_rule"], "rules/01")

        # Now pass `inputs` checksum check and re-run train_loss -> should route to rules/02
        ck_script = self.root / "ck.py"
        ck_script.write_text(
            "import json, sys; from pathlib import Path\n"
            "Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)\n"
            "(Path(sys.argv[1]) / 'checksums.json').write_text(json.dumps({'step1': 'abc123'}))\n",
            encoding="utf-8",
        )
        in_proc, in_receipt = self._run_check(
            "inputs",
            [
                "--base-cmd",
                f"{{python}} {ck_script} {{artifact_dir}}",
                "--target-cmd",
                f"{{python}} {ck_script} {{artifact_dir}}",
            ],
        )
        self.assertEqual(in_proc.returncode, 0, in_proc.stdout + in_proc.stderr)
        self.assertEqual(in_receipt["status"], "pass")

        proc2, receipt2 = self._run_check(
            "train_loss",
            [
                "--base-cmd",
                f"{{python}} {b_script} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_script} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(proc2.returncode, 0)
        self.assertEqual(receipt2["symptom"]["suggested_rule"], "rules/02")

    def test_step2_divergence_routes_to_rules_03(self) -> None:
        b_steps = {"steps": {"1": {"loss": 1.2500, "grad_norm": 0.5}, "2": {"loss": 0.3775, "grad_norm": 0.45}}}
        t_steps = {"steps": {"1": {"loss": 1.2500, "grad_norm": 0.5}, "2": {"loss": 1.2900, "grad_norm": 0.45}}}
        b_script = _write_emitter_script(self.root / "b_s2.py", {"1": b_steps})
        t_script = _write_emitter_script(self.root / "t_s2.py", {"1": t_steps})

        proc, receipt = self._run_check(
            "train_loss",
            [
                "--base-cmd",
                f"{{python}} {b_script} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_script} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(receipt["symptom"]["first_divergent_step"], 2)
        self.assertEqual(receipt["symptom"]["suggested_rule"], "rules/03")

    def test_band_check_three_runs_inconclusive_and_loss_tol_override_works(self) -> None:
        plan_path = self.run_root / 'check-plan.json'
        plan = json.loads(plan_path.read_text())
        plan['checks'][2]['numerical_mode'] = 'non_deterministic'
        plan_path.write_text(json.dumps(plan))
        base_runs = {
            "1": {"steps": {"1": {"loss": 0.37750}, "2": {"loss": 0.36000}}},
            "2": {"steps": {"1": {"loss": 0.37754}, "2": {"loss": 0.36005}}},
            "3": {"steps": {"1": {"loss": 0.37752}, "2": {"loss": 0.36002}}},
        }
        target_runs = {
            "1": {"steps": {"1": {"loss": 0.37751}, "2": {"loss": 0.36001}}},
            "2": {"steps": {"1": {"loss": 0.37755}, "2": {"loss": 0.36004}}},
            "3": {"steps": {"1": {"loss": 0.37753}, "2": {"loss": 0.36003}}},
        }
        b_script = _write_emitter_script(self.root / "b_band.py", base_runs)
        t_script = _write_emitter_script(self.root / "t_band.py", target_runs)

        proc, receipt = self._run_check(
            "train_loss",
            [
                "--runs-per-side",
                "3",
                "--base-cmd",
                f"{{python}} {b_script} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_script} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
        self.assertEqual(receipt["status"], "inconclusive")
        plan['checks'][2]['numerical_mode'] = 'deterministic'
        plan_path.write_text(json.dumps(plan))

        # Explicit --loss-tol override passes a 0.005 diff and records override policy
        b_one = _write_emitter_script(self.root / "b_tol.py", {"1": {"steps": {"1": {"loss": 1.000}}}})
        t_one = _write_emitter_script(self.root / "t_tol.py", {"1": {"steps": {"1": {"loss": 1.005}}}})
        proc_tol, rec_tol = self._run_check(
            "train_loss",
            [
                "--loss-tol",
                "0.01",
                "--base-cmd",
                f"{{python}} {b_one} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_one} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertEqual(proc_tol.returncode, 0, proc_tol.stdout + proc_tol.stderr)
        self.assertEqual(rec_tol["metrics"]["tolerance_policy"], "override")
        self.assertEqual(rec_tol["metrics"]["loss_tol"], 0.01)

    def test_dirty_base_path_causes_check_failure(self) -> None:
        steps = {"steps": {"1": {"loss": 1.0}}}
        b_script = _write_emitter_script(self.root / "b_clean.py", {"1": steps})
        t_script = _write_emitter_script(self.root / "t_clean.py", {"1": steps})
        # Mutate read-only base repo
        (self.base / "train.py").write_text("print('mutated')\n", encoding="utf-8")

        proc, receipt = self._run_check(
            "train_loss",
            [
                "--base-cmd",
                f"{{python}} {b_script} {{artifact_dir}} {{run_idx}}",
                "--target-cmd",
                f"{{python}} {t_script} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(receipt["status"], "fail")
        self.assertFalse(receipt["base_clean"])
        self.assertTrue(receipt["dirty_base_paths"])

    def test_strict_band_rejects_wildly_unstable_target_and_missing_channels(self) -> None:
        # P1 #3: deterministic base [1, 1, 1] vs wildly divergent target [0.5, 5.0, 10.0] must FAIL
        b_det = {
            "1": {"steps": {"1": {"loss": 1.0}}},
            "2": {"steps": {"1": {"loss": 1.0}}},
            "3": {"steps": {"1": {"loss": 1.0}}},
        }
        t_wild = {
            "1": {"steps": {"1": {"loss": 0.5}}},
            "2": {"steps": {"1": {"loss": 5.0}}},
            "3": {"steps": {"1": {"loss": 10.0}}},
        }
        b_s = _write_emitter_script(self.root / "b_det.py", b_det)
        t_s = _write_emitter_script(self.root / "t_wild.py", t_wild)
        proc_w, rec_w = self._run_check(
            "train_loss",
            [
                "--runs-per-side", "3",
                "--base-cmd", f"{{python}} {b_s} {{artifact_dir}} {{run_idx}}",
                "--target-cmd", f"{{python}} {t_s} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(proc_w.returncode, 0)
        self.assertEqual(rec_w["status"], "fail")

        # P1 #4: target omitting loss/grad_norm and step 2 while matching only lr must FAIL
        b_full = _write_emitter_script(
            self.root / "b_full.py",
            {"1": {"steps": {"1": {"loss": 1.0, "lr": 1e-4}, "2": {"loss": 0.8, "lr": 1e-4}}}},
        )
        t_partial = _write_emitter_script(
            self.root / "t_partial.py",
            {"1": {"steps": {"1": {"lr": 1e-4}}}},
        )
        proc_p, rec_p = self._run_check(
            "train_loss",
            [
                "--base-cmd", f"{{python}} {b_full} {{artifact_dir}} {{run_idx}}",
                "--target-cmd", f"{{python}} {t_partial} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(proc_p.returncode, 0)
        self.assertIn("missing BASE training step", str(rec_p["message"]))

    def test_empty_inputs_and_zero_byte_eval_artifacts_fail(self) -> None:
        empty_ck = self.root / "empty_ck.py"
        empty_ck.write_text(
            "import sys; from pathlib import Path\n"
            "Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)\n"
            "(Path(sys.argv[1]) / 'checksums.json').write_text('{}')\n",
            encoding="utf-8",
        )
        p_in, r_in = self._run_check(
            "inputs",
            [
                "--base-cmd", f"{{python}} {empty_ck} {{artifact_dir}}",
                "--target-cmd", f"{{python}} {empty_ck} {{artifact_dir}}",
            ],
        )
        self.assertNotEqual(p_in.returncode, 0)
        self.assertEqual(r_in["status"], "fail")

        zero_eval = self.root / "zero_eval.py"
        zero_eval.write_text(
            "import sys; from pathlib import Path\n"
            "Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)\n"
            "(Path(sys.argv[1]) / 'results.jsonl').write_text('')\n",
            encoding="utf-8",
        )
        p_ev, r_ev = self._run_check(
            "eval",
            ["--target-cmd", f"{{python}} {zero_eval} {{artifact_dir}}"],
        )
        self.assertNotEqual(p_ev.returncode, 0)
        self.assertEqual(r_ev["status"], "fail")

    def test_stale_inputs_receipt_does_not_skip_rules_01_routing(self) -> None:
        ck = self.root / "ck_ok.py"
        ck.write_text(
            "import json, sys; from pathlib import Path\n"
            "Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)\n"
            "(Path(sys.argv[1]) / 'checksums.json').write_text(json.dumps({'step1': 'aaa'}))\n",
            encoding="utf-8",
        )
        p_in, _ = self._run_check(
            "inputs",
            [
                "--base-cmd", f"{{python}} {ck} {{artifact_dir}}",
                "--target-cmd", f"{{python}} {ck} {{artifact_dir}}",
            ],
        )
        self.assertEqual(p_in.returncode, 0)

        # Reserve before the target patch. The stale inputs evidence must not route Rule 2.
        steps = {'steps': {str(k): {'loss': 1.0, 'action_loss': 1.0, 'grad_norm': 0.5} for k in range(1, 6)}}
        baseline = _write_emitter_script(self.root / 'baseline.py', {'1': steps})
        self._run_check('train_loss', ['--base-cmd', f'{{python}} {baseline} {{artifact_dir}}', '--target-cmd', f'{{python}} {baseline} {{artifact_dir}}'])
        reserved = subprocess.run([sys.executable, str(RUN_PY), 'check', 'train_loss', '--run-root', str(self.run_root), '--reserve-repair', '--hypothesis', 'registry change'], env=self.env, capture_output=True, text=True)
        self.assertEqual(reserved.returncode, 0, reserved.stderr)
        # Edit transplant so prior inputs receipt is now stale
        reg = self.transplant / "loongforge/embodied/model/registry.py"
        reg.write_text(reg.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")

        b_s = _write_emitter_script(self.root / "b_stale.py", {"1": {"steps": {"1": {"loss": 1.0}}}})
        t_s = _write_emitter_script(self.root / "t_stale.py", {"1": {"steps": {"1": {"loss": 1.5}}}})
        p_tl, r_tl = self._run_check(
            "train_loss",
            [
                '--repair-round', '1',
                "--base-cmd", f"{{python}} {b_s} {{artifact_dir}} {{run_idx}}",
                "--target-cmd", f"{{python}} {t_s} {{artifact_dir}} {{run_idx}}",
            ],
        )
        self.assertNotEqual(p_tl.returncode, 0)
        self.assertEqual(r_tl["symptom"]["suggested_rule"], "rules/01")


if __name__ == "__main__":
    unittest.main()
