from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = REPO_ROOT / "plugins" / "add-embodied-model"
GUARD_HOOK = PLUGIN_ROOT / "hooks" / "guard-base-readonly.py"
SESSION_HOOK = PLUGIN_ROOT / "hooks" / "session-start.py"
SCRIPTS_DIR = PLUGIN_ROOT / "skills" / "add-embodied-model" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from runtime import TaskConfig, record_active_task, write_json  # noqa: E402


def _make_task(tmp: Path, name: str, bases: list[Path], target: Path) -> Path:
    run_root = tmp / f"run_{name}"
    run_root.mkdir(parents=True, exist_ok=True)
    task = TaskConfig(
        model=f"model-{name}",
        model_slug=f"model_{name}",
        base_paths=[str(b) for b in bases],
        transplant_path=str(target),
        landing_dir="loongforge/embodied",
        scope="all",
        base_env="/env/base/python",
        target_env="/env/target/python",
        run_root=str(run_root),
    )
    write_json(run_root / "task.json", task.to_dict())
    record_active_task(task)
    return run_root


class TestHooks(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.state_dir = self.tmp / "state"
        self.env = {
            k: v for k, v in os.environ.items()
            if k not in ("ADD_EMBODIED_MODEL_RUN_ROOT", "ADD_EMBODIED_MODEL_SESSION_HOOK")
        }
        self.env["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.state_dir)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _run_guard(self, payload: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(GUARD_HOOK)],
            input=payload, text=True, capture_output=True, env=self.env, check=False,
        )

    def _run_session(self, runtime: str, cwd: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {**self.env, **(extra_env or {})}
        return subprocess.run(
            [sys.executable, str(SESSION_HOOK), runtime],
            input=json.dumps({"cwd": str(cwd)}), text=True, capture_output=True, env=env, check=False,
        )

    def test_guard_blocks_base_paths_symlinks_traversal_and_allows_target(self) -> None:
        base1 = self.tmp / "base_repo_1"
        base2 = self.tmp / "base_repo_2"
        target = self.tmp / "LoongForge"
        for d in (base1, base2, target):
            d.mkdir()
        os.environ["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.state_dir)
        try:
            _make_task(self.tmp, "giga", [base1, base2], target)
        finally:
            os.environ.pop("ADD_EMBODIED_MODEL_STATE_DIR", None)

        symlink_in_target = target / "sneaky_link"
        symlink_in_target.symlink_to(base1)
        at_symlink = target / "@link"
        at_symlink.symlink_to(base1)

        blocked_cases = [
            ("direct base1", str(base1 / "train.py")),
            ("direct base2", str(base2 / "dataset.py")),
            ("dotdot traversal", str(target / ".." / "base_repo_1" / "model.py")),
            ("symlink into base", str(symlink_in_target / "config.py")),
            ("pi single-@ prefix to @link", "@@link/train.py"),
            ("single-@ prefix to normal symlink", "@sneaky_link/config.py"),
            ("file uri", f"file://{base2}/sub/op.py"),
        ]
        for label, path in blocked_cases:
            payload = json.dumps({"tool_name": "Edit", "tool_input": {"file_path": path}, "cwd": str(target)})
            res = self._run_guard(payload)
            self.assertEqual(res.returncode, 2, f"expected BLOCK for {label}: {res.stderr}")
            self.assertIn("BLOCKED", res.stderr)

        # Target edits and Bash calls are allowed.
        allow_target = json.dumps({"tool_name": "Write", "tool_input": {"file_path": str(target / "a.py")}, "cwd": str(target)})
        self.assertEqual(self._run_guard(allow_target).returncode, 0)

        allow_bash = json.dumps({"tool_name": "Bash", "tool_input": {"command": f"echo hi > {base1}/x"}, "cwd": str(target)})
        self.assertEqual(self._run_guard(allow_bash).returncode, 0)

        # Malformed JSON fails closed when cwd has an active task.
        res_bad = subprocess.run(
            [sys.executable, str(GUARD_HOOK)],
            input="{bad json", text=True, capture_output=True, cwd=str(target), env=self.env, check=False,
        )
        self.assertEqual(res_bad.returncode, 2)

    def test_session_start_summary_mute_switch_and_git_worktree_isolation(self) -> None:
        orphan = self.tmp / "orphan"
        orphan.mkdir()
        quiet = self._run_session("claude", orphan)
        self.assertEqual(quiet.returncode, 0)
        self.assertEqual(quiet.stdout.strip(), "")

        # Two separate Git worktrees resolve independent tasks without cross-talk.
        main_repo = self.tmp / "LoongForge_main"
        wt_b = self.tmp / "LoongForge_wt_b"
        base_a = self.tmp / "base_a"
        base_b = self.tmp / "base_b"
        for d in (main_repo, base_a, base_b):
            d.mkdir()
        subprocess.run(["git", "-C", str(main_repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(main_repo), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(main_repo), "config", "user.name", "Test"], check=True)
        (main_repo / "README.md").write_text("hi\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(main_repo), "add", "."], check=True)
        subprocess.run(["git", "-C", str(main_repo), "commit", "-q", "-m", "init"], check=True)
        subprocess.run(["git", "-C", str(main_repo), "worktree", "add", "-q", "-b", "feat-b", str(wt_b)], check=True)

        os.environ["ADD_EMBODIED_MODEL_STATE_DIR"] = str(self.state_dir)
        try:
            _make_task(self.tmp, "alpha", [base_a], main_repo)
            _make_task(self.tmp, "beta", [base_b], wt_b)
        finally:
            os.environ.pop("ADD_EMBODIED_MODEL_STATE_DIR", None)

        res_a = self._run_session("pi", main_repo)
        res_b = self._run_session("codex", wt_b)
        self.assertEqual(res_a.returncode, 0)
        self.assertIn("model_alpha", res_a.stdout)
        self.assertIn("rounds: 0/10", res_a.stdout)
        self.assertNotIn("model_beta", res_a.stdout)

        self.assertEqual(res_b.returncode, 0)
        self.assertIn("model_beta", res_b.stdout)
        self.assertNotIn("model_alpha", res_b.stdout)

        # Env switch mutes SessionStart output cleanly.
        muted = self._run_session("claude", main_repo, {"ADD_EMBODIED_MODEL_SESSION_HOOK": "off"})
        self.assertEqual(muted.returncode, 0)
        self.assertEqual(muted.stdout.strip(), "")

    def test_manifests_versions_license_and_skill_contracts(self) -> None:
        self.assertTrue((REPO_ROOT / "LICENSE").is_file())
        pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
        claude_mkt = json.loads((REPO_ROOT / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
        codex_mkt = json.loads((REPO_ROOT / ".agents/plugins/marketplace.json").read_text(encoding="utf-8"))
        claude_plug = json.loads((PLUGIN_ROOT / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
        codex_plug = json.loads((PLUGIN_ROOT / ".codex-plugin/plugin.json").read_text(encoding="utf-8"))
        hooks = json.loads((PLUGIN_ROOT / "hooks/hooks.json").read_text(encoding="utf-8"))
        codex_hooks = json.loads((PLUGIN_ROOT / "hooks/codex-hooks.json").read_text(encoding="utf-8"))
        pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        py_ver = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)

        versions = {
            pkg["version"],
            claude_mkt["plugins"][0]["version"],
            claude_plug["version"],
            codex_plug["version"],
            py_ver.group(1) if py_ver else "",
        }
        self.assertEqual(len(versions), 1, f"manifest versions diverged: {versions}")

        # Hook manifests stay strictly zero-noise and reference existing files.
        self.assertEqual(set(hooks["hooks"].keys()), {"SessionStart", "PreToolUse"})
        self.assertEqual(set(codex_hooks["hooks"].keys()), {"SessionStart"})
        self.assertTrue((REPO_ROOT / pkg["pi"]["extensions"][0]).is_file())
        self.assertEqual(codex_mkt["plugins"][0]["source"]["path"], "./plugins/add-embodied-model")
        self.assertTrue((PLUGIN_ROOT / codex_plug["hooks"]).is_file())

        # Every bundled skill obeys Agent Skills frontmatter & stays self-contained.
        skills_root = (PLUGIN_ROOT / "skills").resolve()
        for skill_md in sorted(skills_root.glob("*/SKILL.md")):
            text = skill_md.read_text(encoding="utf-8")
            fm = text.split("---", 2)[1]
            name_m = re.search(r"^name:\s*(\S+)", fm, re.M)
            self.assertIsNotNone(name_m, f"missing name in {skill_md}")
            self.assertEqual(name_m.group(1), skill_md.parent.name)
            desc_m = re.search(r"description:\s*(.*)", fm, re.S)
            desc = desc_m.group(1).strip() if desc_m else ""
            self.assertTrue(0 < len(desc) <= 1024, f"{skill_md.parent.name} description len={len(desc)} > 1024")

        for md in sorted(skills_root.rglob("*.md")):
            for target in re.findall(r"\]\(([^)#?\s]+)", md.read_text(encoding="utf-8")):
                if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                    continue
                resolved = (md.parent / target).resolve()
                self.assertTrue(resolved.exists(), f"broken link in {md}: {target}")
                resolved.relative_to(skills_root)  # must stay inside skills/


if __name__ == "__main__":
    unittest.main()
