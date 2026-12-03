from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "plugins" / "add-embodied-model" / "skills" / "add-embodied-model" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from check_registration import run_static_registration_check  # noqa: E402
from check_train_loss import compare_train_loss_series  # noqa: E402
from runtime import TaskConfig  # noqa: E402


def _scaffold_valid_loongforge(root: Path, slug: str) -> None:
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


class TestChecks(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _task(self, base: Path, target: Path, slug: str = "demo_vla") -> TaskConfig:
        return TaskConfig(
            model=slug, model_slug=slug, base_paths=[str(base)], transplant_path=str(target),
            landing_dir="loongforge/embodied", scope="all",
            base_env=sys.executable, target_env=sys.executable, run_root=str(self.tmp / "run"),
        )

    def test_registration_enforces_xvla_layout_base_isolation_probes_and_eval_hygiene(self) -> None:
        base = self.tmp / "upstream_repo"
        (base / "upstream_pkg").mkdir(parents=True)
        (base / "upstream_pkg" / "__init__.py").write_text("", encoding="utf-8")

        target = self.tmp / "LoongForge"
        _scaffold_valid_loongforge(target, "demo_vla")
        task = self._task(base, target)

        self.assertTrue(run_static_registration_check(task).passed)

        # 1. Illegal nested subdir under data/datasets/<slug>/
        (target / "loongforge/embodied/data/datasets/demo_vla/utils").mkdir()
        rep = run_static_registration_check(task)
        self.assertFalse(rep.passed)
        self.assertTrue(any("illegal subdirs" in v for v in rep.violations))
        (target / "loongforge/embodied/data/datasets/demo_vla/utils").rmdir()

        # 2. Stray file in data/datasets/ root
        stray = target / "loongforge/embodied/data/datasets/demo_vla_helper.py"
        stray.write_text("x = 1\n", encoding="utf-8")
        rep = run_static_registration_check(task)
        self.assertFalse(rep.passed)
        self.assertTrue(any("data/datasets/ root" in v for v in rep.violations))
        stray.unlink()

        # 3. BASE package import + default-ON parity probe
        modeling = target / "loongforge/embodied/model/demo_vla/modeling_demo_vla.py"
        modeling.write_text(
            '@register_model("demo_vla")\n'
            'import os\n'
            'from upstream_pkg import foo\n'
            'WPROBE = os.getenv("WPROBE", "1")\n',
            encoding="utf-8",
        )
        rep = run_static_registration_check(task)
        self.assertFalse(rep.passed)
        self.assertTrue(any("upstream_pkg" in v for v in rep.violations))
        self.assertTrue(any("not default-OFF" in v for v in rep.violations))

        # Restore clean modeling file and check AST validation for wrong slug / comment-only MODEL_SCHEMA
        modeling.write_text('@register_model("wrong_model")\nclass Model: pass\n', encoding="utf-8")
        config_map = target / "loongforge/embodied/train/config_map.py"
        config_map.write_text('MODEL_SCHEMA = {}  # demo_vla\n', encoding="utf-8")
        rep = run_static_registration_check(task)
        self.assertFalse(rep.passed)
        self.assertTrue(any("@register_model('demo_vla')" in v for v in rep.violations))
        self.assertTrue(any("MODEL_SCHEMA" in v for v in rep.violations))

        # Restore valid files and check _internal eval file leak
        modeling.write_text('@register_model("demo_vla")\nclass Model: pass\n', encoding="utf-8")
        config_map.write_text('MODEL_SCHEMA = {"demo_vla": object}\n', encoding="utf-8")
        eval_dir = target / "examples/embodied/demo_vla/eval"
        eval_dir.mkdir(parents=True)
        (eval_dir / "run_libero_eval_internal.sh").write_text("#!/bin/sh\n", encoding="utf-8")
        rep = run_static_registration_check(task)
        self.assertFalse(rep.passed)
        self.assertTrue(any("_internal" in v for v in rep.violations))

    def test_train_loss_fp32_strict_omissions_nondet_override_and_symptom_routing(self) -> None:
        base_series = {
            s: {"loss": 0.5 + 0.1 * s, "action_loss": 0.25, "grad_norm": 1.0}
            for s in range(1, 6)
        }

        # Exact match passes under strict fp32 bit equality.
        ok = compare_train_loss_series(
            [base_series], [base_series],
            required_steps=[1, 2, 3, 4, 5],
            required_channels=["loss", "action_loss", "grad_norm"],
        )
        self.assertEqual(ok.status, "pass")

        # Adjacent fp32 ULP (0x3f000000 vs 0x3f000001) must FAIL under strict mode.
        val_a = struct.unpack("!f", bytes.fromhex("3f000000"))[0]
        val_b = struct.unpack("!f", bytes.fromhex("3f000001"))[0]
        run_a = {s: {"loss": val_a, "grad_norm": 1.0} for s in range(1, 6)}
        run_b = {s: {"loss": val_b if s == 1 else val_a, "grad_norm": 1.0} for s in range(1, 6)}
        ulp_fail = compare_train_loss_series([run_a], [run_b], required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "grad_norm"])
        self.assertEqual(ulp_fail.status, "fail")
        self.assertEqual(ulp_fail.symptom["suggested_rule"], "rules/01")

        # Same step-1 divergence routes to rules/02 when inputs already passed.
        r2 = compare_train_loss_series(
            [run_a], [run_b], inputs_already_passed=True,
            required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "grad_norm"],
        )
        self.assertEqual(r2.symptom["suggested_rule"], "rules/02")

        # Step-1 loss matches but step-2 diverges -> rules/03.
        step2_div = {s: dict(v) for s, v in base_series.items()}
        step2_div[2]["loss"] += 0.05
        r3 = compare_train_loss_series(
            [base_series], [step2_div],
            required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "action_loss", "grad_norm"],
        )
        self.assertEqual(r3.status, "fail")
        self.assertEqual(r3.symptom["suggested_rule"], "rules/03")

        # Missing step in target fails (no intersection masking).
        short = {s: dict(v) for s, v in base_series.items() if s <= 4}
        omission = compare_train_loss_series(
            [base_series], [short],
            required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "action_loss", "grad_norm"],
        )
        self.assertEqual(omission.status, "fail")
        self.assertIn("omissions", omission.metrics)

        # Non-deterministic mode with <3 runs per side is inconclusive.
        nd = compare_train_loss_series(
            [base_series, base_series], [base_series, base_series],
            numerical_mode="non_deterministic",
            required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "action_loss", "grad_norm"],
        )
        self.assertEqual(nd.status, "inconclusive")

        # Explicit --loss-tol override passes within bound and fails outside bound.
        slight = {s: dict(v) for s, v in base_series.items()}
        slight[1]["loss"] += 0.005
        self.assertEqual(
            compare_train_loss_series(
                [base_series], [slight], loss_tol=0.01,
                required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "action_loss", "grad_norm"],
            ).status,
            "pass",
        )
        self.assertEqual(
            compare_train_loss_series(
                [base_series], [slight], loss_tol=0.001,
                required_steps=[1, 2, 3, 4, 5], required_channels=["loss", "action_loss", "grad_norm"],
            ).status,
            "fail",
        )


if __name__ == "__main__":
    unittest.main()
