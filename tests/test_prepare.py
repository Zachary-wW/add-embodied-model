from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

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


class PrepareCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base1 = self.root / "giga-brain-0"
        self.base2 = self.root / "giga-datasets"
        self.transplant = self.root / "LoongForge"
        _init_git_repo(self.base1, {"train/train.py": "print('base')\n"})
        _init_git_repo(self.base2, {"giga_datasets/__init__.py": ""})
        _init_git_repo(
            self.transplant,
            {
                "loongforge/embodied/model/registry.py": "MODEL_REGISTRY = {}\n",
                "loongforge/embodied/train/config_map.py": "MODEL_SCHEMA = {}\n",
                "loongforge/embodied/data/datasets/dataset_builder.py": "_DATASET_STRATEGY_LOADERS = {}\n",
            },
        )
        self.base_py = _make_python_symlink(self.root / "env_base")
        self.target_py = _make_python_symlink(self.root / "env_target")
        self.tokenizer = self.root / "assets" / "tokenizer"
        self.ckpt = self.root / "assets" / "ckpt"
        self.datasets = self.root / "assets" / "datasets"
        for p in (self.tokenizer, self.ckpt, self.datasets):
            p.mkdir(parents=True, exist_ok=True)
        self.run_root = self.root / "run-root"
        self.state_dir = self.root / "state"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_prepare(self, extra_args: list[str] | None = None, **overrides: str | list[str]) -> subprocess.CompletedProcess[str]:
        base_paths = overrides.get("base_paths", [str(self.base1), str(self.base2)])
        cmd = [
            sys.executable,
            str(RUN_PY),
            "prepare",
            "--model",
            str(overrides.get("model", "giga-brain0.7")),
            "--transplant-path",
            str(overrides.get("transplant_path", self.transplant)),
            "--base-env",
            str(overrides.get("base_env", self.base_py)),
            "--target-env",
            str(overrides.get("target_env", self.target_py)),
            "--tokenizer",
            str(overrides.get("tokenizer", self.tokenizer)),
            "--ckpt",
            str(overrides.get("ckpt", self.ckpt)),
            "--datasets",
            str(overrides.get("datasets", self.datasets)),
            "--run-root",
            str(overrides.get("run_root", self.run_root)),
        ]
        for bp in base_paths:  # type: ignore[union-attr]
            cmd.extend(["--base-path", str(bp)])
        if extra_args:
            cmd.extend(extra_args)
        env = dict(os.environ)
        env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.state_dir)
        return subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)

    def test_prepare_multi_base_paths_and_idempotent_rerun(self) -> None:
        t0 = time.perf_counter()
        proc = self._run_prepare()
        elapsed = time.perf_counter() - t0
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLess(elapsed, 3.0)

        task = json.loads((self.run_root / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(task["model"], "giga-brain0.7")
        self.assertEqual(task["model_slug"], "giga_brain0_7")
        self.assertEqual(len(task["base_paths"]), 2)
        self.assertEqual(task["max_rounds"], 10)
        self.assertEqual(task["trust_mode"], "local")
        self.assertIsNone(task["loss_tol"])
        self.assertEqual(len(task["base_repo_snapshots"]), 2)
        self.assertTrue(all(s["is_git_repo"] and s["head_commit"] for s in task["base_repo_snapshots"]))

        plan = json.loads((self.run_root / "check-plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["tolerance_policy"], "strict")
        self.assertEqual(plan["max_rounds"], 10)
        self.assertEqual([c["check_id"] for c in plan["checks"]], ["registration", "inputs", "train_loss", "eval"])

        base_env = json.loads((self.run_root / "env" / "base-env.json").read_text(encoding="utf-8"))
        target_env = json.loads((self.run_root / "env" / "target-env.json").read_text(encoding="utf-8"))
        self.assertEqual(base_env["role"], "base")
        self.assertEqual(target_env["role"], "target")
        self.assertIn("env_diff", target_env)

        git_status = subprocess.run(
            ["git", "-C", str(self.transplant), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(git_status.stdout.strip(), "")
        self.assertTrue((self.transplant / ".git" / "add-embodied-model-active.json").is_file())

        proc2 = self._run_prepare(["--loss-tol", "0.01", "--scope", "train"])
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        task2 = json.loads((self.run_root / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(task2["loss_tol"], 0.01)
        self.assertEqual(task2["scope"], "train")

    def test_rejects_swapped_base_and_transplant_roles(self) -> None:
        proc = self._run_prepare(
            base_paths=[str(self.transplant)],
            transplant_path=str(self.base1),
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("role swap", proc.stderr)

    def test_rejects_identical_base_and_target_env(self) -> None:
        proc = self._run_prepare(target_env=str(self.base_py))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("isolated", proc.stderr)

    def test_rejects_same_sys_prefix_conda_or_system_python_symlinks(self) -> None:
        raw_a = self.root / "sys_a" / "bin"
        raw_b = self.root / "sys_b" / "bin"
        raw_a.mkdir(parents=True)
        raw_b.mkdir(parents=True)
        (raw_a / "python").symlink_to(sys.executable)
        (raw_b / "python").symlink_to(sys.executable)
        proc = self._run_prepare(base_env=str(raw_a / "python"), target_env=str(raw_b / "python"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("share the same Python environment prefix", proc.stderr)

    def test_rejects_non_finite_loss_tol(self) -> None:
        for bad_val in ("nan", "inf", "-0.1"):
            proc = self._run_prepare(["--loss-tol", bad_val])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--loss-tol must be a finite number > 0", proc.stderr)

    def test_rejects_missing_declared_asset(self) -> None:
        proc = self._run_prepare(ckpt=str(self.root / "does-not-exist"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("declared ckpt path does not exist", proc.stderr)

    def test_rejects_run_root_inside_base_paths(self) -> None:
        proc = self._run_prepare(run_root=str(self.base1 / "evidence"))
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("outside all read-only base_paths", proc.stderr)


if __name__ == "__main__":
    unittest.main()
