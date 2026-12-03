from __future__ import annotations

import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ROOT = REPO_ROOT / "plugins" / "add-embodied-model"
SKILLS_ROOT = PLUGIN_ROOT / "skills"
ENTRY_SKILL_DIR = SKILLS_ROOT / "add-embodied-model"
ENTRY_SKILL = ENTRY_SKILL_DIR / "SKILL.md"
RUN_PY = ENTRY_SKILL_DIR / "scripts" / "run.py"


class SkillContractTests(unittest.TestCase):
    def test_all_four_skills_have_valid_frontmatter(self) -> None:
        for skill_name in (
            "add-embodied-model",
            "model-adaptation",
            "precision-alignment",
            "vla-model-eval-adapter",
        ):
            skill_md = SKILLS_ROOT / skill_name / "SKILL.md"
            self.assertTrue(skill_md.is_file(), f"missing {skill_md}")
            text = skill_md.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("---\n"), f"{skill_name} missing YAML frontmatter start")
            end = text.find("\n---\n", 4)
            self.assertNotEqual(end, -1, f"{skill_name} missing YAML frontmatter end")
            fm = text[4:end]
            self.assertIn(f"name: {skill_name}", fm)
            self.assertIn("description:", fm)

    def test_entry_skill_within_220_line_budget(self) -> None:
        lines = ENTRY_SKILL.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(lines), 220, f"entry SKILL.md too long: {len(lines)} lines (limit 220)")

    def test_entry_skill_referenced_paths_and_cli_subcommands_exist(self) -> None:
        text = ENTRY_SKILL.read_text(encoding="utf-8")
        rel_links = re.findall(r"\]\(([^)]+)\)", text)
        for rel in rel_links:
            if rel.startswith("http"):
                continue
            target = (ENTRY_SKILL_DIR / rel).resolve()
            self.assertTrue(target.exists(), f"broken link in SKILL.md: {rel} -> {target}")

        for backtick_path in (
            "../model-adaptation/SKILL.md",
            "../precision-alignment/SKILL.md",
            "../vla-model-eval-adapter/SKILL.md",
            "../model-adaptation/tools/codenorm.py",
            "../precision-alignment/tools/read_tb.py",
            "../precision-alignment/rules/01-input-alignment.md",
            "../precision-alignment/rules/02-forward-loss-alignment.md",
            "../precision-alignment/rules/03-backward-optimizer-alignment.md",
            "scripts/run.py",
        ):
            self.assertTrue(
                (ENTRY_SKILL_DIR / backtick_path).resolve().exists(),
                f"missing referenced file: {backtick_path}",
            )

        help_out = subprocess.run(
            [sys.executable, str(RUN_PY), "--help"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for cmd in ("prepare", "check", "report"):
            self.assertIn(cmd, help_out)
            self.assertIn(f"run.py {cmd}", text)

        self.assertIn("max 10 rounds", text.lower())

    def test_section_5_3_fixes_present_and_retired_patterns_removed(self) -> None:
        ma_skill = (SKILLS_ROOT / "model-adaptation" / "SKILL.md").read_text(encoding="utf-8")
        ma_r1 = (SKILLS_ROOT / "model-adaptation" / "rules" / "01-dataset-sampling-alignment.md").read_text(encoding="utf-8")
        ma_r3 = (SKILLS_ROOT / "model-adaptation" / "rules" / "03-trainer-alignment.md").read_text(encoding="utf-8")
        pa_skill = (SKILLS_ROOT / "precision-alignment" / "SKILL.md").read_text(encoding="utf-8")
        pa_tools_readme = (SKILLS_ROOT / "precision-alignment" / "tools" / "README.md").read_text(encoding="utf-8")
        eval_skill = (SKILLS_ROOT / "vla-model-eval-adapter" / "SKILL.md").read_text(encoding="utf-8")

        # model-adaptation: 5 real registries, flat xvla layout, native DeepSpeed, dual-env
        for token in (
            "MODEL_SCHEMA",
            "_DATASET_STRATEGY_LOADERS",
            "register_sampler_builder",
            "_TRAINER_CLASSES",
            "FinetuneTrainer",
            "base_env",
            "target_env",
            "base_paths",
        ):
            self.assertIn(token, ma_skill, f"model-adaptation/SKILL.md missing {token}")
        self.assertIn("datasets/xvla/", ma_r1)
        self.assertIn("--dataset-strategy", ma_r1)
        self.assertIn("--distributed-strategy", ma_r3)
        self.assertIn("--loss-log-rank", ma_r3)

        # precision-alignment: outer ruler + surgical drill-down, no reap_gpus.sh, native flags
        self.assertIn("run.py check train_loss", pa_skill)
        self.assertIn("--loss-tol", pa_skill)
        self.assertIn("artifacts/base/", pa_skill)
        self.assertIn("pids.json", pa_skill)
        self.assertIn("--distributed-strategy deepspeed", pa_skill)
        self.assertNotIn("reap_gpus.sh", pa_skill)
        self.assertNotIn("reap_gpus.sh", pa_tools_readme)
        self.assertFalse((SKILLS_ROOT / "precision-alignment" / "tools" / "reap_gpus.sh").exists())

        # vla-model-eval-adapter: discover support; preserve paired registry/decoder contracts.
        self.assertIn('Discover the set', eval_skill)
        self.assertNotIn('already cover 10 models', eval_skill)
        self.assertIn("ee_quat.py", eval_skill)
        self.assertIn("_FACTORY_MODULES", eval_skill)
        self.assertIn("_MODULES", eval_skill)
        self.assertNotIn("_internal.yaml", eval_skill)
        self.assertNotIn("eval_internal.sh", eval_skill)
        self.assertNotIn("one _internal", eval_skill)

        # Zero stale data/common/ across all skill docs
        for md in SKILLS_ROOT.rglob("*.md"):
            content = md.read_text(encoding="utf-8")
            self.assertNotIn("data/common/", content, f"stale data/common/ found in {md}")


if __name__ == "__main__":
    unittest.main()
