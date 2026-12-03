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
PLUGIN_ROOT = REPO_ROOT / "plugins" / "add-embodied-model"
HOOKS_DIR = PLUGIN_ROOT / "hooks"
SESSION_START = HOOKS_DIR / "session-start.sh"
GUARD_SCRIPT = HOOKS_DIR / "guard-base-readonly.py"
RUN_PY = PLUGIN_ROOT / "skills" / "add-embodied-model" / "scripts" / "run.py"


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


class HookContractAndBehaviorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.base1 = self.root / "giga-brain-0"
        self.base2 = self.root / "giga-datasets"
        self.transplant = self.root / "LoongForge"
        _init_git_repo(self.base1, {"train/train.py": "print('base1')\n"})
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
        self.run_root = self.root / "run-root"
        self.state_dir = self.root / "state"
        self.base_env = dict(os.environ)
        self.base_env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.state_dir)
        self.base_env.pop("ADD_EMBODIED_MODEL_RUN_ROOT", None)

        proc = subprocess.run(
            [
                sys.executable,
                str(RUN_PY),
                "prepare",
                "--model",
                "giga-brain0.7",
                "--base-path",
                str(self.base1),
                "--base-path",
                str(self.base2),
                "--transplant-path",
                str(self.transplant),
                "--base-env",
                str(self.base_py),
                "--target-env",
                str(self.target_py),
                "--run-root",
                str(self.run_root),
            ],
            capture_output=True,
            text=True,
            env=self.base_env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_guard(self, payload: str | dict[str, object], env: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        return subprocess.run(
            [sys.executable, str(GUARD_SCRIPT)],
            input=raw,
            capture_output=True,
            text=True,
            env=env or self.base_env,
            cwd=str(cwd or self.transplant),
            check=False,
        )

    def test_hook_manifests_zero_noise_contract(self) -> None:
        claude_hooks = json.loads((HOOKS_DIR / "hooks.json").read_text(encoding="utf-8"))["hooks"]
        self.assertEqual(set(claude_hooks.keys()), {"SessionStart", "PreToolUse"})
        self.assertEqual(claude_hooks["PreToolUse"][0]["matcher"], "Edit|Write")

        codex_hooks = json.loads((HOOKS_DIR / "codex-hooks.json").read_text(encoding="utf-8"))["hooks"]
        self.assertEqual(set(codex_hooks.keys()), {"SessionStart"})

        codex_plugin = json.loads((PLUGIN_ROOT / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(codex_plugin["hooks"], "./hooks/codex-hooks.json")

        pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
        self.assertIn("./plugins/add-embodied-model/pi/index.ts", pkg["pi"]["extensions"])
        self.assertTrue((PLUGIN_ROOT / "pi" / "index.ts").is_file())
        self.assertTrue(os.access(SESSION_START, os.X_OK))
        self.assertTrue(os.access(GUARD_SCRIPT, os.X_OK))

    def test_session_start_emits_compact_summary_when_active_and_silent_when_inactive(self) -> None:
        proc = subprocess.run(
            [str(SESSION_START), "claude"],
            input=json.dumps({"cwd": str(self.transplant)}),
            capture_output=True,
            text=True,
            env=self.base_env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        lines = [line for line in proc.stdout.strip().splitlines() if line]
        self.assertGreater(len(lines), 0)
        self.assertLessEqual(len(lines), 12)
        self.assertIn("giga-brain0.7", proc.stdout)
        self.assertIn("max_rounds: 10", proc.stdout)
        self.assertIn(str(self.base1), proc.stdout)
        self.assertIn(str(self.base2), proc.stdout)

        inactive_dir = self.root / "unrelated"
        inactive_dir.mkdir()
        proc_idle = subprocess.run(
            [str(SESSION_START), "codex"],
            input=json.dumps({"cwd": str(inactive_dir)}),
            capture_output=True,
            text=True,
            env=self.base_env,
            check=False,
        )
        self.assertEqual(proc_idle.returncode, 0, proc_idle.stderr)
        self.assertEqual(proc_idle.stdout.strip(), "")

    def test_guard_blocks_direct_nested_traversal_and_symlink_writes_into_any_base_path(self) -> None:
        symlink_to_base2 = self.transplant / "sneaky_link"
        symlink_to_base2.symlink_to(self.base2)

        blocked_cases = [
            {"tool_name": "Edit", "tool_input": {"file_path": str(self.base1 / "train" / "train.py")}, "cwd": str(self.transplant)},
            {"tool_name": "Write", "tool_input": {"file_path": str(self.base2 / "new_dir" / "new_file.py")}, "cwd": str(self.transplant)},
            {"tool_name": "Edit", "tool_input": {"file_path": "../giga-brain-0/train/train.py"}, "cwd": str(self.transplant)},
            {"tool_name": "Write", "tool_input": {"path": str(symlink_to_base2 / "escaped.py")}, "cwd": str(self.transplant)},
            {"tool_name": "Write", "tool_input": {"path": f"@{self.base1 / 'train' / 'train.py'}"}, "cwd": str(self.transplant)},
            {"tool_name": "Edit", "tool_input": {"path": f"file://{self.base2 / 'giga_datasets' / '__init__.py'}"}, "cwd": str(self.transplant)},
            {"tool_name": "Edit", "tool_input": {"filePath": str(self.base1 / "train" / "train.py")}, "cwd": str(self.transplant)},
            {"tool_name": "Write", "tool_input": {}, "cwd": str(self.transplant)},
        ]
        for payload in blocked_cases:
            res = self._run_guard(payload)
            self.assertEqual(res.returncode, 2, f"expected block for {payload}, got rc={res.returncode}")
            self.assertIn("BLOCKED:", res.stderr)

    def test_guard_allows_transplant_writes_and_ignores_bash(self) -> None:
        allowed_cases = [
            {"tool_name": "Edit", "tool_input": {"file_path": str(self.transplant / "loongforge/embodied/model/registry.py")}, "cwd": str(self.transplant)},
            {"tool_name": "Write", "tool_input": {"path": "loongforge/embodied/data/datasets/giga_brain0_7/__init__.py"}, "cwd": str(self.transplant)},
            {"tool_name": "Bash", "tool_input": {"command": f"ls {self.base1}"}, "cwd": str(self.transplant)},
        ]
        for payload in allowed_cases:
            res = self._run_guard(payload)
            self.assertEqual(res.returncode, 0, f"expected allow for {payload}, stderr={res.stderr}")

    def test_guard_malformed_stdin_fail_closed_when_active_and_fail_open_when_inactive(self) -> None:
        res_active = self._run_guard("{not valid json")
        self.assertEqual(res_active.returncode, 2)
        self.assertIn("BLOCKED:", res_active.stderr)

        empty_state = self.root / "empty-state"
        empty_state.mkdir()
        idle_dir = self.root / "idle-ws"
        idle_dir.mkdir()
        env_idle = dict(self.base_env)
        env_idle["ADD_EMBODIED_MODEL_STATE_DIR"] = str(empty_state)
        res_idle = self._run_guard("{not valid json", env=env_idle, cwd=idle_dir)
        self.assertEqual(res_idle.returncode, 0, res_idle.stderr)

    def test_hook_invocation_latency_p95_under_100ms(self) -> None:
        payload = json.dumps(
            {
                "tool_name": "Edit",
                "tool_input": {"file_path": str(self.transplant / "loongforge/embodied/model/registry.py")},
                "cwd": str(self.transplant),
            }
        )
        guard_times_ms: list[float] = []
        session_times_ms: list[float] = []
        session_payload = json.dumps({"cwd": str(self.transplant)})

        for _ in range(20):
            t0 = time.perf_counter()
            r1 = self._run_guard(payload)
            guard_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(r1.returncode, 0)

            t1 = time.perf_counter()
            r2 = subprocess.run(
                [str(SESSION_START), "claude"],
                input=session_payload,
                capture_output=True,
                text=True,
                env=self.base_env,
                check=False,
            )
            session_times_ms.append((time.perf_counter() - t1) * 1000.0)
            self.assertEqual(r2.returncode, 0)

        guard_times_ms.sort()
        session_times_ms.sort()
        guard_p95 = guard_times_ms[18]
        session_p95 = session_times_ms[18]
        self.assertLess(guard_p95, 100.0, f"guard p95 too high: {guard_p95:.1f}ms")
        self.assertLess(session_p95, 100.0, f"session-start p95 too high: {session_p95:.1f}ms")


if __name__ == "__main__":
    unittest.main()
