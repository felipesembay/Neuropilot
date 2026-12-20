"""Unit tests for E05-I7 protected final evaluation script and guards (never touches real holdout splits)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from neuropilot.bc.evaluation.metrics import HoldoutProtectedError, enforce_split_access

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_final_evaluation_e05_i7.py"
PROTOCOL_PATH = (
    REPO_ROOT / "experiments" / "behavioral_cloning" / "final_evaluation_e05_i7" / "protocol_frozen.json"
)


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_final_evaluation_e05_i7_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestE05I7ProtectedEvaluationGuards(unittest.TestCase):
    def test_default_holdout_guard_remains_active_and_script_blocks_without_flag(self) -> None:
        for split in ("test", "ood"):
            with self.assertRaises(HoldoutProtectedError):
                enforce_split_access(split)

        mod = _load_script_module()
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(HoldoutProtectedError):
                mod.run_final_evaluation(
                    protocol_path=PROTOCOL_PATH,
                    output_dir=Path(td),
                    authorize_protected_holdout_eval=False,
                )

    def test_frozen_protocol_matches_required_five_candidates_and_two_protected_splits(self) -> None:
        self.assertTrue(PROTOCOL_PATH.is_file(), "Frozen E05-I7 protocol JSON must exist.")
        proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertTrue(proto["frozen_before_holdout_access"])
        keys = [c["key"] for c in proto["frozen_candidates"]]
        self.assertEqual(
            keys,
            ["BC-01 V3", "BC-01 V5-B", "BC-01 V5-A", "BC-01 V4-C", "BC-03 MobileNetV3"],
        )
        for c in proto["frozen_candidates"]:
            self.assertEqual(c["seed"], 42)
            self.assertEqual(c["public_output_space"], "physical")
            self.assertFalse(c["apply_external_throttle_decode"])
            self.assertTrue(c["checkpoint_relpath"].endswith("/best.pt"))

        pops = proto["protected_populations"]
        self.assertEqual(pops["test"]["session_id"], "20261214-161027")
        self.assertEqual(pops["test"]["map"], "freestyle")
        self.assertEqual(pops["ood"]["session_id"], "20261213-162128")
        self.assertEqual(pops["ood"]["map"], "warehouse")

    def test_intermediate_throttle_and_plot_helpers_on_synthetic_data(self) -> None:
        mod = _load_script_module()
        y_true = np.array([
            [0.10, 0.0, 0.0, 0.0],
            [0.30, 0.0, 0.0, 0.0],
            [0.60, 0.0, 0.0, 0.0],
            [0.95, 0.0, 0.0, 0.0],
        ])
        y_pred = np.array([
            [0.15, 0.0, 0.0, 0.0],
            [0.40, 0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0, 0.0],
            [0.90, 0.0, 0.0, 0.0],
        ])
        inter = mod._compute_intermediate_throttle(y_true, y_pred)
        self.assertEqual(inter["n_samples"], 2)
        self.assertAlmostEqual(inter["mae"], (0.10 + 0.36) / 2.0, places=6)
        self.assertAlmostEqual(inter["pred_high_sat_on_intermediate_frac"], 0.5, places=6)

        with tempfile.TemporaryDirectory() as td:
            p1 = mod._plot_throttle_distributions_panel(
                y_true,
                {"BC-01 V3": y_pred},
                Path(td) / "thr.svg",
                title="Synthetic Throttle Dist",
            )
            p2 = mod._plot_cross_population_bars(
                {"Val": {"BC-01 V3": 0.12}, "Test": {"BC-01 V3": 0.15}},
                ["BC-01 V3"],
                Path(td) / "cross.svg",
                title="Synthetic Cross Pop",
                y_label="MAE",
            )
            self.assertIn("<svg", p1.read_text(encoding="utf-8"))
            self.assertIn("<svg", p2.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
