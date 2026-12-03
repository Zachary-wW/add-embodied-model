from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from fixture_support import enhance_target_fixture, write_build_driver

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
    for rel, content in enhance_target_fixture(files).items():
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


class ReportCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base = self.root / "giga-brain-0"
        self.transplant = self.root / "LoongForge"
        _init_git_repo(self.base, {"giga_brain_0/__init__.py": "X = 1\n"})
        _init_git_repo(
            self.transplant,
            {
                "loongforge/embodied/model/registry.py": "MODEL_REGISTRY = {}\n",
                "loongforge/embodied/model/demo_vla/modeling_demo_vla.py": (
                    "from loongforge.embodied.model.registry import register_model\n"
                    "@register_model('demo_vla')\n"
                    "class DemoVLAModel:\n"
                    "    pass\n"
                ),
                "loongforge/embodied/model/demo_vla/model_configuration_demo_vla.py": (
                    "class DemoVLAConfig:\n"
                    "    model_type = 'demo_vla'\n"
                ),
                "loongforge/embodied/train/config_map.py": "MODEL_SCHEMA = {'demo_vla': None}\n",
                "loongforge/embodied/data/datasets/dataset_builder.py": "_DATASET_STRATEGY_LOADERS = {'default': None}\n",
                "loongforge/embodied/data/datasets/demo_vla/__init__.py": "",
                "loongforge/embodied/data/datasets/demo_vla/transforms/__init__.py": "",
                "loongforge/embodied/data/datasets/demo_vla/transforms/data_configuration_demo_vla.py": "",
            },
        )
        self.base_py = _make_python_symlink(self.root / "env_base")
        self.target_py = _make_python_symlink(self.root / "env_target")
        self.run_root = self.root / "run-root"
        self.env = dict(os.environ)
        self.env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.root / "state")

        self.build_driver = write_build_driver(self.root / 'build.py')
        self.emitter = self.root / "emit.py"
        self.emitter.write_text(
            "import json, sys; from pathlib import Path\n"
            "art = Path(sys.argv[1]); art.mkdir(parents=True, exist_ok=True)\n"
            "val = float(sys.argv[2])\n"
            "(art / 'metrics.json').write_text(json.dumps({'steps': {str(step): {'loss': val, 'action_loss': val, 'grad_norm': 0.5} for step in range(1, 6)}}))\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(RUN_PY), *args],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )

    def _prepare_and_pass_train_scope(self, extra_prep: list[str] | None = None, target_val: str = "1.0") -> None:
        prep = self._run(
            "prepare",
            "--model",
            "demo-vla",
            "--scope",
            "train",
            "--base-path",
            str(self.base),
            "--transplant-path",
            str(self.transplant),
            "--base-env",
            str(self.base_py),
            "--target-env",
            str(self.target_py),
            "--run-root",
            str(self.run_root),
            "--loss-channel", "action_loss",
            *(extra_prep or []),
        )
        self.assertEqual(prep.returncode, 0, prep.stderr)

        reg = self._run("check", "registration", "--run-root", str(self.run_root), '--target-cmd', f'{{python}} {self.build_driver} {{artifact_dir}}')
        self.assertEqual(reg.returncode, 0, reg.stdout + reg.stderr)

        tl = self._run(
            "check",
            "train_loss",
            "--run-root",
            str(self.run_root),
            "--base-cmd",
            f"{{python}} {self.emitter} {{artifact_dir}} 1.0",
            "--target-cmd",
            f"{{python}} {self.emitter} {{artifact_dir}} {target_val}",
        )
        self.assertEqual(tl.returncode, 0, tl.stdout + tl.stderr)

    def test_fresh_pass_and_invalidation_on_tracked_and_untracked_edits(self) -> None:
        self._prepare_and_pass_train_scope()

        t0 = time.perf_counter()
        rep = self._run("report", "--run-root", str(self.run_root))
        elapsed = time.perf_counter() - t0
        self.assertEqual(rep.returncode, 0, rep.stdout + rep.stderr)
        self.assertLess(elapsed, 1.5, f"report took {elapsed:.2f}s")

        md = (self.run_root / "report.md").read_text(encoding="utf-8")
        self.assertIn("READY FOR PR", md)
        self.assertIn("trust_mode: local", md)
        self.assertIn("STRICT (`precision-alignment` default)", md)

        # Modify a tracked file -> receipts must become stale and report must fail
        mod = self.transplant / "loongforge/embodied/model/demo_vla/modeling_demo_vla.py"
        orig = mod.read_text(encoding="utf-8")
        mod.write_text(orig + "# tiny edit\n", encoding="utf-8")

        rep_stale = self._run("report", "--run-root", str(self.run_root))
        self.assertNotEqual(rep_stale.returncode, 0)
        md_stale = (self.run_root / "report.md").read_text(encoding="utf-8")
        self.assertIn("NOT READY FOR PR", md_stale)
        self.assertIn("**stale**", md_stale)

        # Restore tracked file -> fresh again, then add an untracked source file -> stale again
        mod.write_text(orig, encoding="utf-8")
        self.assertEqual(self._run("report", "--run-root", str(self.run_root)).returncode, 0)

        extra = self.transplant / "loongforge/embodied/model/demo_vla/untracked_helper.py"
        extra.write_text("Y = 2\n", encoding="utf-8")
        rep_untracked = self._run("report", "--run-root", str(self.run_root))
        self.assertNotEqual(rep_untracked.returncode, 0)
        self.assertIn("**stale**", (self.run_root / "report.md").read_text(encoding="utf-8"))

    def test_dirty_base_paths_fails_report_even_when_receipts_fresh(self) -> None:
        self._prepare_and_pass_train_scope()
        (self.base / "giga_brain_0/__init__.py").write_text("X = 999\n", encoding="utf-8")

        rep = self._run("report", "--run-root", str(self.run_root))
        self.assertNotEqual(rep.returncode, 0)
        md = (self.run_root / "report.md").read_text(encoding="utf-8")
        self.assertIn("NO (DIRTY)", md)
        self.assertIn("NOT READY FOR PR", md)

    def test_preserves_not_run_and_transparently_displays_loss_tol_override(self) -> None:
        self._prepare_and_pass_train_scope(extra_prep=["--loss-tol", "0.01"], target_val="1.005")
        rep = self._run("report", "--run-root", str(self.run_root))
        self.assertEqual(rep.returncode, 0, rep.stdout + rep.stderr)
        md = (self.run_root / "report.md").read_text(encoding="utf-8")
        self.assertIn("USER OVERRIDE (`--loss-tol 0.01`)", md)
        self.assertIn("| `eval` | `no` | `-` | `not_run` | **not_run** |", md)


if __name__ == "__main__":
    unittest.main()
