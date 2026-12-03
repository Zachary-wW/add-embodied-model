from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from fixture_support import complete_steps, enhance_target_fixture, write_build_driver

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ROOT = REPO_ROOT / "plugins" / "add-embodied-model"
RUN_PY = PLUGIN_ROOT / "skills" / "add-embodied-model" / "scripts" / "run.py"
SESSION_START = PLUGIN_ROOT / "hooks" / "session-start.sh"
GUARD_SCRIPT = PLUGIN_ROOT / "hooks" / "guard-base-readonly.py"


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


class EndToEndNegativeGauntletTests(unittest.TestCase):
    """Exercises every anti-false-positive invariant end-to-end across the full plugin."""

    def test_full_gauntlet_four_base_repos_and_all_failure_modes(self) -> None:
        t_start = time.perf_counter()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bases = [
                root / "giga-brain-0",
                root / "giga-datasets",
                root / "giga-models",
                root / "giga-train",
            ]
            _init_git_repo(bases[0], {"giga_brain_0/__init__.py": "VERSION = '0.7'\n"})
            _init_git_repo(bases[1], {"giga_datasets/__init__.py": ""})
            _init_git_repo(bases[2], {"giga_models/__init__.py": ""})
            _init_git_repo(bases[3], {"giga_train/__init__.py": ""})

            transplant = root / "LoongForge"
            _init_git_repo(
                transplant,
                {
                    "loongforge/embodied/model/registry.py": "MODEL_REGISTRY = {}\n",
                    "loongforge/embodied/model/giga_brain0_7/modeling_giga_brain0_7.py": (
                        "from loongforge.embodied.model.registry import register_model\n"
                        "@register_model('giga_brain0_7')\n"
                        "class GigaBrain07Model:\n"
                        "    pass\n"
                    ),
                    "loongforge/embodied/model/giga_brain0_7/model_configuration_giga_brain0_7.py": (
                        "class GigaBrain07Config:\n"
                        "    model_type = 'giga_brain0_7'\n"
                    ),
                    "loongforge/embodied/train/config_map.py": "MODEL_SCHEMA = {'giga_brain0_7': None}\n",
                    "loongforge/embodied/data/datasets/dataset_builder.py": (
                        "_DATASET_STRATEGY_LOADERS = {'default': None, 'giga_brain0_7': None}\n"
                    ),
                    "loongforge/embodied/data/datasets/giga_brain0_7/__init__.py": "",
                    "loongforge/embodied/data/datasets/giga_brain0_7/giga_brain0_7_dataset.py": "# flat custom dataset\n",
                    "loongforge/embodied/data/datasets/giga_brain0_7/transforms/__init__.py": "",
                    "loongforge/embodied/data/datasets/giga_brain0_7/transforms/data_configuration_giga_brain0_7.py": "",
                },
            )

            base_py = _make_python_symlink(root / "env_base")
            target_py = _make_python_symlink(root / "env_target")
            run_root = root / "run-root"
            env = dict(os.environ)
            env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(root / "state")
            env.pop("ADD_EMBODIED_MODEL_RUN_ROOT", None)

            build_driver = write_build_driver(root / 'build.py')
            def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
                if args[:2] == ('check', 'registration'):
                    args = (*args, '--target-cmd', f'{{python}} {build_driver} {{artifact_dir}}')
                return subprocess.run(
                    [sys.executable, str(RUN_PY), *args],
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )

            # 1. Swapped base_paths / transplant_path must be rejected
            swapped = run_cli(
                "prepare",
                "--model", "giga-brain0.7",
                "--base-path", str(transplant),
                "--transplant-path", str(bases[0]),
                "--base-env", str(base_py),
                "--target-env", str(target_py),
                "--run-root", str(run_root),
            )
            self.assertNotEqual(swapped.returncode, 0)
            self.assertIn("role swap", swapped.stderr)

            # 2. Valid prepare with 4 read-only base repos
            prep_args = [
                "prepare",
                "--model", "giga-brain0.7",
                "--scope", "train",
                '--loss-channel', 'action_loss',
                "--transplant-path", str(transplant),
                "--base-env", str(base_py),
                "--target-env", str(target_py),
                "--run-root", str(run_root),
            ]
            for bp in bases:
                prep_args.extend(["--base-path", str(bp)])
            prep = run_cli(*prep_args)
            self.assertEqual(prep.returncode, 0, prep.stderr)

            # 3. SessionStart emits compact summary for all 3 harnesses
            for rt in ("claude", "codex", "pi"):
                ss = subprocess.run(
                    [str(SESSION_START), rt],
                    input=json.dumps({"cwd": str(transplant)}),
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(ss.returncode, 0, ss.stderr)
                self.assertIn("giga-brain0.7", ss.stdout)
                self.assertIn("max_rounds: 10", ss.stdout)

            # 4. Guard blocks direct & symlink writes into ALL 4 base repos
            for idx, bp in enumerate(bases):
                direct = subprocess.run(
                    [sys.executable, str(GUARD_SCRIPT)],
                    input=json.dumps({"tool_name": "Edit", "tool_input": {"file_path": str(bp / "README.md")}, "cwd": str(transplant)}),
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                self.assertEqual(direct.returncode, 2, f"failed to block direct edit to base[{idx}]")

                link = transplant / f"link_base_{idx}"
                link.symlink_to(bp)
                escaped = subprocess.run(
                    [sys.executable, str(GUARD_SCRIPT)],
                    input=json.dumps({"tool_name": "Write", "tool_input": {"path": str(link / "injected.py")}, "cwd": str(transplant)}),
                    capture_output=True,
                    text=True,
                    env=env,
                    check=False,
                )
                link.unlink()
                self.assertEqual(escaped.returncode, 2, f"failed to block symlink escape to base[{idx}]")

            # 5. Nested subdir in data/datasets/<model>/ fails registration
            bad_nested = transplant / "loongforge/embodied/data/datasets/giga_brain0_7/dataset"
            bad_nested.mkdir()
            (bad_nested / "bad.py").write_text("", encoding="utf-8")
            self.assertNotEqual(run_cli("check", "registration", "--run-root", str(run_root)).returncode, 0)
            (bad_nested / "bad.py").unlink()
            bad_nested.rmdir()

            # 6. base_paths import leak fails registration
            mod_file = transplant / "loongforge/embodied/model/giga_brain0_7/modeling_giga_brain0_7.py"
            orig_mod = mod_file.read_text(encoding="utf-8")
            mod_file.write_text(orig_mod + "\nimport giga_brain_0\n", encoding="utf-8")
            self.assertNotEqual(run_cli("check", "registration", "--run-root", str(run_root)).returncode, 0)
            mod_file.write_text(orig_mod, encoding="utf-8")

            # 7. Clean registration now passes
            self.assertEqual(run_cli("check", "registration", "--run-root", str(run_root)).returncode, 0)

            # 8. Missing declared artifact with exit 0 fails train_loss
            noop = root / "noop.py"
            noop.write_text("print('done')\n", encoding="utf-8")
            miss_res = run_cli(
                "check", "train_loss", "--run-root", str(run_root),
                "--base-cmd", f"{{python}} {noop}",
                "--target-cmd", f"{{python}} {noop}",
            )
            self.assertNotEqual(miss_res.returncode, 0)

            # 9. Step-1 divergence routes to rules/01; Step-2 divergence routes to rules/03
            emitter = root / "emit.py"
            emitter.write_text(
                "import json, sys; from pathlib import Path\n"
                "art = Path(sys.argv[1]); art.mkdir(parents=True, exist_ok=True)\n"
                "(art / 'metrics.json').write_text(sys.argv[2], encoding='utf-8')\n",
                encoding="utf-8",
            )
            b_json = json.dumps(complete_steps({"steps": {"1": {"loss": 1.0, "grad_norm": 0.4}, "2": {"loss": 0.8, "grad_norm": 0.3}}}))
            t_s1 = json.dumps(complete_steps({"steps": {"1": {"loss": 1.2, "grad_norm": 0.4}, "2": {"loss": 0.9, "grad_norm": 0.3}}}))
            t_s2 = json.dumps(complete_steps({"steps": {"1": {"loss": 1.0, "grad_norm": 0.4}, "2": {"loss": 0.95, "grad_norm": 0.3}}}))

            self.assertNotEqual(
                run_cli(
                    "check", "train_loss", "--run-root", str(run_root),
                    "--base-cmd", f"{{python}} {emitter} {{artifact_dir}} '{b_json}'",
                    "--target-cmd", f"{{python}} {emitter} {{artifact_dir}} '{t_s1}'",
                ).returncode,
                0,
            )
            r_s1 = json.loads((run_root / "checks/train_loss/002/receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(r_s1["symptom"]["suggested_rule"], "rules/01")

            self.assertNotEqual(
                run_cli(
                    "check", "train_loss", "--run-root", str(run_root),
                    "--base-cmd", f"{{python}} {emitter} {{artifact_dir}} '{b_json}'",
                    "--target-cmd", f"{{python}} {emitter} {{artifact_dir}} '{t_s2}'",
                    "--hypothesis", "fix step-1 input transform",
                ).returncode,
                0,
            )
            r_s2 = json.loads((run_root / "checks/train_loss/003/receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(r_s2["symptom"]["suggested_rule"], "rules/03")

            # 10. Matching train_loss + fresh report passes
            self.assertEqual(
                run_cli(
                    "check", "train_loss", "--run-root", str(run_root),
                    "--base-cmd", f"{{python}} {emitter} {{artifact_dir}} '{b_json}'",
                    "--target-cmd", f"{{python}} {emitter} {{artifact_dir}} '{b_json}'",
                    "--hypothesis", "fix LambdaLR step-0 reset",
                ).returncode,
                0,
            )
            self.assertEqual(run_cli("report", "--run-root", str(run_root)).returncode, 0)
            self.assertIn("READY FOR PR", (run_root / "report.md").read_text(encoding="utf-8"))

            # 11. Post-check edit invalidates prior pass receipts as stale
            mod_file.write_text(orig_mod + "\n# post-check edit\n", encoding="utf-8")
            self.assertNotEqual(run_cli("report", "--run-root", str(run_root)).returncode, 0)
            self.assertIn("**stale**", (run_root / "report.md").read_text(encoding="utf-8"))
            mod_file.write_text(orig_mod, encoding="utf-8")

            # 12. Dirty base_path detected by report even when transplant is restored
            (bases[2] / "giga_models/__init__.py").write_text("# dirty\n", encoding="utf-8")
            self.assertNotEqual(run_cli("report", "--run-root", str(run_root)).returncode, 0)
            self.assertIn("NO (DIRTY)", (run_root / "report.md").read_text(encoding="utf-8"))

        elapsed = time.perf_counter() - t_start
        self.assertLess(elapsed, 15.0, f"E2E gauntlet took too long: {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
