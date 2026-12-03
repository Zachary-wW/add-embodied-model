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


class CheckRegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._cls_tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._cls_tmp.name)
        cls.base = cls.root / "giga-brain-0"
        cls.transplant = cls.root / "LoongForge"
        _init_git_repo(cls.base, {"giga_brain_0/__init__.py": "VALUE = 1\n"})
        _init_git_repo(
            cls.transplant,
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
                "loongforge/embodied/train/config_map.py": (
                    "MODEL_SCHEMA = {'demo_vla': None}\n"
                ),
                "loongforge/embodied/data/datasets/dataset_builder.py": (
                    "_DATASET_STRATEGY_LOADERS = {'default': None, 'demo_vla': None}\n"
                ),
                "loongforge/embodied/data/datasets/demo_vla/__init__.py": "",
                "loongforge/embodied/data/datasets/demo_vla/transforms/__init__.py": "",
                "loongforge/embodied/data/datasets/demo_vla/transforms/data_configuration_demo_vla.py": "",
            },
        )
        cls.build_driver = write_build_driver(cls.root / 'build.py')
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
                "demo-vla",
                "--base-path",
                str(cls.base),
                "--transplant-path",
                str(cls.transplant),
                "--base-env",
                str(cls.base_py),
                "--target-env",
                str(cls.target_py),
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

    def tearDown(self) -> None:
        pass

    def _run_reg_check(self) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
        proc = subprocess.run(
            [sys.executable, str(RUN_PY), "check", "registration", "--run-root", str(self.run_root), '--target-cmd', f'{{python}} {self.build_driver} {{artifact_dir}}'],
            capture_output=True,
            text=True,
            env=self.env,
            check=False,
        )
        attempts = sorted((self.run_root / "checks" / "registration").iterdir())
        receipt = json.loads((attempts[-1] / "receipt.json").read_text(encoding="utf-8"))
        return proc, receipt

    def test_valid_flat_layout_passes(self) -> None:
        proc, receipt = self._run_reg_check()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(receipt["status"], "pass")
        self.assertTrue(receipt["base_clean"])
        self.assertTrue(str(receipt["transplant_fingerprint"]).startswith("sha256:"))

    def test_rejects_illegal_nested_subdir_in_datasets_model(self) -> None:
        bad_dir = self.transplant / "loongforge/embodied/data/datasets/demo_vla/schema"
        bad_dir.mkdir(parents=True)
        (bad_dir / "__init__.py").write_text("", encoding="utf-8")

        proc, receipt = self._run_reg_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(receipt["status"], "fail")
        self.assertIn("illegal subdirs: ['schema']", str(receipt["message"]))

    def test_rejects_stray_model_file_in_datasets_root(self) -> None:
        stray = self.transplant / "loongforge/embodied/data/datasets/demo_vla_dataset.py"
        stray.write_text("# stray\n", encoding="utf-8")

        proc, receipt = self._run_reg_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("dumped in data/datasets/ root", str(receipt["message"]))

    def test_rejects_base_package_import_and_hardcoded_base_path(self) -> None:
        mod = self.transplant / "loongforge/embodied/model/demo_vla/modeling_demo_vla.py"
        mod.write_text(
            mod.read_text(encoding="utf-8") + f"\nfrom giga_brain_0 import VALUE\nPATH = '{self.base}'\n",
            encoding="utf-8",
        )
        proc, receipt = self._run_reg_check()
        self.assertNotEqual(proc.returncode, 0)
        msg = str(receipt["message"])
        self.assertIn("prohibited import of upstream BASE package 'giga_brain_0'", msg)
        self.assertIn("hardcoded read-only base_path reference", msg)

    def test_rejects_default_on_parity_probe(self) -> None:
        mod = self.transplant / "loongforge/embodied/model/demo_vla/modeling_demo_vla.py"
        mod.write_text(
            mod.read_text(encoding="utf-8") + "\nimport os\nFLAG = os.environ.get('WPROBE', '1')\n",
            encoding="utf-8",
        )
        proc, receipt = self._run_reg_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("parity probe not default-OFF", str(receipt["message"]))

    def test_rejects_untracked_custom_trainer_leak_and_numeric_parity_seed_default(self) -> None:
        trainer_file = self.transplant / "loongforge/embodied/train/trainers/custom/demo_vla.py"
        trainer_file.parent.mkdir(parents=True, exist_ok=True)
        trainer_file.write_text(
            "import os\nimport giga_brain_0\nSEED = os.environ.get('PARITY_DATA_SEED', '42')\n",
            encoding="utf-8",
        )
        proc, receipt = self._run_reg_check()
        self.assertNotEqual(proc.returncode, 0)
        msg = str(receipt["message"])
        self.assertIn("prohibited import of upstream BASE package 'giga_brain_0'", msg)
        self.assertIn("parity seed env defaults to non-empty/non-zero", msg)

    def test_rejects_internal_eval_file_in_open_source_tree(self) -> None:
        internal_yaml = self.transplant / "examples/embodied/demo_vla/eval/configs/libero/smoke_internal.yaml"
        internal_yaml.parent.mkdir(parents=True, exist_ok=True)
        internal_yaml.write_text("server: {}\n", encoding="utf-8")

        proc, receipt = self._run_reg_check()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("_internal eval files", str(receipt["message"]))

    def test_live_loongforge_xvla_static_passes_and_dreamzero_nested_fails(self) -> None:
        lf_path = Path('/workspace/LoongForge')
        if not (lf_path / 'loongforge/embodied/data/datasets/xvla').is_dir():
            self.skipTest('/workspace/LoongForge not available for read-only static audit')
        scripts = RUN_PY.parent
        sys.path.insert(0, str(scripts))
        from check_registration import run_static_registration_check
        from schema import TaskConfig
        task = TaskConfig.from_dict(json.loads((self.run_root / 'task.json').read_text()))
        task.transplant_path = str(lf_path)
        for name, expected in (('xvla', True), ('dreamzero', False)):
            task.model = task.model_slug = name
            report = run_static_registration_check(task)
            self.assertEqual(report.passed, expected, report.violations)
            if not expected:
                self.assertTrue(any('illegal subdirs' in item for item in report.violations))


if __name__ == "__main__":
    unittest.main()
