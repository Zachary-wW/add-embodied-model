from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ROOT = REPO_ROOT / "plugins" / "add-embodied-model"
SKILLS_ROOT = PLUGIN_ROOT / "skills"


class ManifestAndBundleTests(unittest.TestCase):
    def test_claude_manifests_valid_and_consistent(self) -> None:
        marketplace = json.loads(
            (REPO_ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8")
        )
        plugin = json.loads(
            (PLUGIN_ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
        )
        self.assertEqual(marketplace["name"], "add-embodied-model")
        self.assertEqual(len(marketplace["plugins"]), 1)
        entry = marketplace["plugins"][0]
        self.assertEqual(entry["name"], plugin["name"])
        self.assertEqual(entry["version"], plugin["version"])
        self.assertTrue((REPO_ROOT / entry["source"]).resolve().is_dir())

    def test_codex_manifests_valid_and_consistent(self) -> None:
        marketplace = json.loads(
            (REPO_ROOT / ".agents" / "plugins" / "marketplace.json").read_text(encoding="utf-8")
        )
        plugin = json.loads(
            (PLUGIN_ROOT / ".codex-plugin" / "plugin.json").read_text(encoding="utf-8")
        )
        self.assertEqual(marketplace["name"], "add-embodied-model")
        self.assertEqual(len(marketplace["plugins"]), 1)
        entry = marketplace["plugins"][0]
        self.assertEqual(entry["name"], plugin["name"])
        self.assertEqual(entry["source"]["source"], "local")
        self.assertIn("CODEX", entry["policy"]["products"])
        plugin_dir = (REPO_ROOT / entry["source"]["path"]).resolve()
        self.assertEqual(plugin_dir, PLUGIN_ROOT.resolve())
        self.assertTrue((plugin_dir / plugin["skills"]).resolve().is_dir())

    def test_pi_package_manifest_valid(self) -> None:
        pkg = json.loads((REPO_ROOT / "package.json").read_text(encoding="utf-8"))
        self.assertEqual(pkg["name"], "add-embodied-model")
        self.assertIn("pi-package", pkg["keywords"])
        pi_cfg = pkg["pi"]
        self.assertIn("./plugins/add-embodied-model/skills", pi_cfg["skills"])
        for rel in pi_cfg["skills"]:
            self.assertTrue((REPO_ROOT / rel).resolve().is_dir())

    def test_three_embodied_skills_bundled_directly_without_sync_tools(self) -> None:
        expected = {
            "model-adaptation": ["SKILL.md", "rules", "tools"],
            "precision-alignment": ["SKILL.md", "rules", "tools"],
            "vla-model-eval-adapter": ["SKILL.md"],
        }
        for skill_name, required_entries in expected.items():
            skill_dir = SKILLS_ROOT / skill_name
            self.assertTrue(skill_dir.is_dir(), f"missing bundled skill: {skill_name}")
            for entry in required_entries:
                self.assertTrue((skill_dir / entry).exists(), f"missing {skill_name}/{entry}")
            content = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
            self.assertTrue(content.startswith("---\n"), f"{skill_name}/SKILL.md missing YAML frontmatter")
            self.assertIn(f"name: {skill_name}", content)

        self.assertFalse(list((REPO_ROOT / 'tools').glob('*sync*')))
        self.assertFalse((SKILLS_ROOT / "add-embodied-model" / "skills.lock.json").exists())


if __name__ == "__main__":
    unittest.main()
