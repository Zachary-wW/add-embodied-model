from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PY = REPO_ROOT / "plugins" / "add-embodied-model" / "skills" / "add-embodied-model" / "scripts" / "run.py"


def _make_fake_python_env(env_dir: Path) -> Path:
    """Create a lightweight isolated Python venv with a distinct sys.prefix."""
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--symlinks", str(env_dir)], check=True)
    return env_dir / "bin" / "python"


def _init_loongforge(root: Path, slug: str) -> None:
    landing = root / "loongforge" / "embodied"
    (landing / "model" / slug).mkdir(parents=True)
    (landing / "model" / slug / f"modeling_{slug}.py").write_text(
        f'@register_model("{slug}")\nclass Model: pass\n', encoding="utf-8"
    )
    (landing / "model" / slug / f"model_configuration_{slug}.py").write_text(
        f'class Config:\n    model_type = "{slug}"\n', encoding="utf-8"
    )
    (landing / "train").mkdir(parents=True)
    (landing / "train" / "config_map.py").write_text(
        f'MODEL_SCHEMA = {{"{slug}": object}}\n', encoding="utf-8"
    )
    ds_dir = landing / "data" / "datasets" / slug
    (ds_dir / "transforms").mkdir(parents=True)
    (ds_dir / "__init__.py").write_text("", encoding="utf-8")
    (ds_dir / "transforms" / f"data_configuration_{slug}.py").write_text("", encoding="utf-8")
    (landing / "data" / "datasets" / "dataset_builder.py").write_text(
        f'_DATASET_STRATEGY_LOADERS = {{"{slug}": None}}\n', encoding="utf-8"
    )


class TestWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.base_repo = self.tmp / "upstream_giga"
        self.base_repo.mkdir()
        (self.base_repo / "train.py").write_text("print('base')\n", encoding="utf-8")

        self.target_repo = self.tmp / "LoongForge"
        _init_loongforge(self.target_repo, "giga_brain0_7")

        self.base_py = _make_fake_python_env(self.tmp / "env_base")
        self.target_py = _make_fake_python_env(self.tmp / "env_target")
        self.run_root = self.tmp / "run_root"

        self.env = dict(os.environ)
        self.env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.tmp / "state")

    def tearDown(self) -> None:
        self._td.cleanup()

    def _cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(RUN_PY), *args],
            text=True, capture_output=True, env=self.env, check=False,
        )

    def test_prepare_rejects_swapped_paths_and_shared_env(self) -> None:
        swapped = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.target_repo),
            "--transplant-path", str(self.base_repo),
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(self.run_root),
        )
        self.assertEqual(swapped.returncode, 2)
        self.assertIn("role swap", swapped.stderr)

        same_env = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--base-env", str(self.base_py),
            "--target-env", str(self.base_py),
            "--run-root", str(self.run_root),
        )
        self.assertEqual(same_env.returncode, 2)
        self.assertIn("isolated", same_env.stderr)

        inside_target = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(self.target_repo / "evidence"),
        )
        self.assertEqual(inside_target.returncode, 2)
        self.assertIn("outside transplant_path", inside_target.stderr)

    def test_security_and_edge_case_regressions(self) -> None:
        # Git BASE repo with git-ignored weights file must still be protected by content fingerprint.
        subprocess.run(["git", "-C", str(self.base_repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(self.base_repo), "config", "user.email", "t@example.com"], check=True)
        subprocess.run(["git", "-C", str(self.base_repo), "config", "user.name", "T"], check=True)
        (self.base_repo / ".gitignore").write_text("weights/\n", encoding="utf-8")
        (self.base_repo / "weights").mkdir()
        (self.base_repo / "weights" / "model.bin").write_bytes(b"orig")
        subprocess.run(["git", "-C", str(self.base_repo), "add", ".gitignore", "train.py"], check=True)
        subprocess.run(["git", "-C", str(self.base_repo), "commit", "-q", "-m", "init"], check=True)

        ckpt = self.tmp / "ckpt.pt"
        ckpt.write_bytes(b"ckpt")

        # Symlinked run_root/env pointing into BASE is rejected before any write.
        bad_root = self.tmp / "bad_root"
        bad_root.mkdir()
        (bad_root / "env").symlink_to(self.base_repo)
        bad_prep = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--scope", "all", "--ckpt", str(ckpt),
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(bad_root),
        )
        self.assertEqual(bad_prep.returncode, 2)

        prep = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--scope", "all", "--ckpt", str(ckpt),
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(self.run_root),
        )
        self.assertEqual(prep.returncode, 0, prep.stderr)

        # Bare 'python' command selects role's isolated sys.prefix via PATH.
        prefix_writer = (
            "import json, pathlib, sys; "
            "p = pathlib.Path(sys.argv[1]) / 'checksums.json'; "
            "p.write_text(json.dumps({'prefix': sys.prefix}))"
        )
        inp_diff = self._cli(
            "check", "inputs", "--run-root", str(self.run_root),
            "--base-cmd", f'python -c "{prefix_writer}" {{artifact_dir}}',
            "--target-cmd", f'python -c "{prefix_writer}" {{artifact_dir}}',
        )
        self.assertEqual(inp_diff.returncode, 1)  # distinct base_env vs target_env prefixes

        # Different key sets with JSON null values fail inputs check.
        null_base = "import json, pathlib, sys; (pathlib.Path(sys.argv[1])/'checksums.json').write_text(json.dumps({'a': None}))"
        null_tgt = "import json, pathlib, sys; (pathlib.Path(sys.argv[1])/'checksums.json').write_text(json.dumps({'b': None}))"
        inp_null = self._cli(
            "check", "inputs", "--run-root", str(self.run_root),
            "--base-cmd", f'{{python}} -c "{null_base}" {{artifact_dir}}',
            "--target-cmd", f'{{python}} -c "{null_tgt}" {{artifact_dir}}',
        )
        self.assertEqual(inp_null.returncode, 1)

        # Eval check with no produced artifact fails.
        empty_eval = self._cli(
            "check", "eval", "--run-root", str(self.run_root),
            "--target-cmd", "{python} -c pass",
        )
        self.assertEqual(empty_eval.returncode, 1)
        self.assertIn("no non-empty artifact", empty_eval.stdout)

        # Command mutating transplant_path mid-check fails even if exit code is 0.
        mutator = (
            f"import pathlib; "
            f"p = pathlib.Path({str(self.target_repo / 'loongforge/embodied/model/giga_brain0_7/modeling_giga_brain0_7.py')!r}); "
            f"p.write_text(p.read_text() + '# mutated\\n')"
        )
        mut_reg = self._cli(
            "check", "registration", "--run-root", str(self.run_root),
            "--target-cmd", f'{{python}} -c "{mutator}"',
        )
        self.assertEqual(mut_reg.returncode, 1)
        self.assertIn("mutated during check execution", mut_reg.stdout)

        # Pass registration + train_loss + eval, then re-prepare with changed num-steps -> receipts become stale.
        reg_ok = self._cli("check", "registration", "--run-root", str(self.run_root))
        self.assertEqual(reg_ok.returncode, 0, reg_ok.stdout)
        writer = (
            "import json, pathlib, sys; "
            "(pathlib.Path(sys.argv[1])/'metrics.json').write_text("
            "json.dumps({'steps': {str(s): {'loss': 0.5, 'grad_norm': 1.0} for s in range(1, 6)}}))"
        )
        tl_ok = self._cli(
            "check", "train_loss", "--run-root", str(self.run_root),
            "--base-cmd", f'{{python}} -c "{writer}" {{artifact_dir}}',
            "--target-cmd", f'{{python}} -c "{writer}" {{artifact_dir}}',
        )
        self.assertEqual(tl_ok.returncode, 0, tl_ok.stdout)
        eval_ok = self._cli(
            "check", "eval", "--run-root", str(self.run_root),
            "--target-cmd", "{python} -c \"import pathlib, sys; (pathlib.Path(sys.argv[1])/'eval.json').write_text('{\\\"ok\\\":true}')\" {artifact_dir}",
        )
        self.assertEqual(eval_ok.returncode, 0, eval_ok.stdout)
        self.assertEqual(self._cli("report", "--run-root", str(self.run_root)).returncode, 0)

        # Symlink report.md pointing into BASE is rejected without modifying BASE.
        (self.run_root / "report.md").unlink()
        (self.run_root / "report.md").symlink_to(self.base_repo / "train.py")
        self.assertEqual(self._cli("report", "--run-root", str(self.run_root)).returncode, 2)
        self.assertEqual((self.base_repo / "train.py").read_text(encoding="utf-8"), "print('base')\n")
        (self.run_root / "report.md").unlink()

        # Re-prepare changing --num-steps invalidates prior receipts via plan_digest.
        re_prep = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--scope", "all", "--ckpt", str(ckpt), "--num-steps", "8",
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(self.run_root),
        )
        self.assertEqual(re_prep.returncode, 0, re_prep.stderr)
        rep_plan_stale = self._cli("report", "--run-root", str(self.run_root))
        self.assertEqual(rep_plan_stale.returncode, 1)
        self.assertIn("check-plan acceptance criteria changed", rep_plan_stale.stdout)

        # Mutating git-ignored file inside BASE is detected by report.
        (self.base_repo / "weights" / "model.bin").write_bytes(b"hacked")
        rep_ignored = self._cli("report", "--run-root", str(self.run_root))
        self.assertEqual(rep_ignored.returncode, 1)
        self.assertIn("base_clean=False", rep_ignored.stdout)

    def test_full_train_scope_closed_loop_staleness_corrupt_and_base_mutation(self) -> None:
        prep = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--scope", "train",
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(self.run_root),
        )
        self.assertEqual(prep.returncode, 0, prep.stderr)
        self.assertTrue((self.run_root / "task.json").is_file())
        self.assertTrue((self.run_root / "env/base-env.json").is_file())
        self.assertTrue((self.run_root / "env/target-env.json").is_file())

        # 1. Registration check passes (static + runtime smoke).
        reg = self._cli(
            "check", "registration", "--run-root", str(self.run_root),
            "--target-cmd", "{python} -c \"print('smoke ok')\"",
        )
        self.assertEqual(reg.returncode, 0, reg.stdout + reg.stderr)

        # 2. train_loss check runs both isolated envs and writes identical 5-step metrics.json.
        writer = (
            "import json, pathlib, sys; "
            "p = pathlib.Path(sys.argv[1]) / 'metrics.json'; "
            "p.write_text(json.dumps({'steps': {str(s): {'loss': 0.5, 'grad_norm': 1.0} for s in range(1, 6)}}))"
        )
        cmd = f'{{python}} -c "{writer}" {{artifact_dir}}'
        tl = self._cli(
            "check", "train_loss", "--run-root", str(self.run_root),
            "--base-cmd", cmd, "--target-cmd", cmd,
        )
        self.assertEqual(tl.returncode, 0, tl.stdout + tl.stderr)

        # 3. Report passes with READY FOR PR.
        rep_ok = self._cli("report", "--run-root", str(self.run_root))
        self.assertEqual(rep_ok.returncode, 0, rep_ok.stdout + rep_ok.stderr)
        report_md = (self.run_root / "report.md").read_text(encoding="utf-8")
        self.assertIn("READY FOR PR", report_md)
        self.assertIn("trust_mode: local", report_md)

        # 4. Corrupt newest attempt directory never falls back to older pass.
        corrupt_dir = self.run_root / "checks/train_loss/002"
        corrupt_dir.mkdir(parents=True)
        (corrupt_dir / "receipt.json").write_text("{broken", encoding="utf-8")
        rep_corrupt = self._cli("report", "--run-root", str(self.run_root))
        self.assertEqual(rep_corrupt.returncode, 1)
        self.assertIn("corrupt", rep_corrupt.stdout)
        (corrupt_dir / "receipt.json").unlink()
        corrupt_dir.rmdir()

        # 5. Editing transplant code marks old receipts stale.
        modeling = self.target_repo / "loongforge/embodied/model/giga_brain0_7/modeling_giga_brain0_7.py"
        modeling.write_text('@register_model("giga_brain0_7")\nclass Model:\n    x = 1\n', encoding="utf-8")
        rep_stale = self._cli("report", "--run-root", str(self.run_root))
        self.assertEqual(rep_stale.returncode, 1)
        self.assertIn("stale", rep_stale.stdout)

        # 6. Mutating read-only BASE fails report and blocks re-prepare.
        (self.base_repo / "train.py").write_text("print('mutated')\n", encoding="utf-8")
        rep_dirty = self._cli("report", "--run-root", str(self.run_root))
        self.assertEqual(rep_dirty.returncode, 1)
        self.assertIn("base_clean=False", rep_dirty.stdout)

        re_prep = self._cli(
            "prepare", "--model", "giga-brain0.7",
            "--base-path", str(self.base_repo),
            "--transplant-path", str(self.target_repo),
            "--scope", "train",
            "--base-env", str(self.base_py),
            "--target-env", str(self.target_py),
            "--run-root", str(self.run_root),
        )
        self.assertEqual(re_prep.returncode, 2)
        self.assertIn("BASE mutated", re_prep.stderr)


if __name__ == "__main__":
    unittest.main()
