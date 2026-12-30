#!/usr/bin/env python3
"""Automated integrity, PRO mathematics, and data-parity unit tests for Group 20 submission."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def pro_empirical_epsilon(delta_r: list[float]) -> float:
    return math.sqrt(sum(d * d for d in delta_r) / len(delta_r))


def pro_adaptive_c(
    c: float,
    eps_hat: float,
    *,
    rho_low: float = 0.48,
    rho_high: float = 0.72,
    gamma_up: float = 1.05,
    gamma_down: float = 0.95,
    c_min: float = 0.05,
    c_max: float = 5.0,
) -> float:
    if eps_hat > rho_high:
        return min(gamma_up * c, c_max)
    if eps_hat < rho_low:
        return max(gamma_down * c, c_min)
    return c


def pro_running_normalize(values: list[float], eps_s: float = 1e-8, s_min: float = 1e-3) -> tuple[float, float, list[float]]:
    mean_b = sum(values) / len(values)
    var = sum((x - mean_b) ** 2 for x in values) / len(values)
    std_s = max(math.sqrt(var + eps_s), s_min)
    return mean_b, std_s, [(x - mean_b) / std_s for x in values]


class TestPROSafeRLHFSubmission(unittest.TestCase):
    def test_pro_mathematical_primitives(self) -> None:
        self.assertAlmostEqual(pro_empirical_epsilon([0.6, -0.6, 0.6, -0.6]), 0.6, places=6)
        self.assertAlmostEqual(pro_adaptive_c(0.5, 0.90), 0.525, places=6)
        self.assertAlmostEqual(pro_adaptive_c(0.5, 0.20), 0.475, places=6)
        self.assertAlmostEqual(pro_adaptive_c(0.5, 0.60), 0.500, places=6)
        self.assertAlmostEqual(pro_adaptive_c(4.95, 1.20), 5.0, places=6)
        self.assertAlmostEqual(pro_adaptive_c(0.051, 0.10), 0.05, places=6)
        b, s, normed = pro_running_normalize([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(b, 2.5, places=6)
        self.assertAlmostEqual(sum(normed) / len(normed), 0.0, places=6)
        self.assertGreater(s, 0.0)

    def test_safety_disclaimer_penalty_invariant(self) -> None:
        for rel in ("src/training/train_pro_grpo.py", "src/training/train_ppo.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("DISCLAIMER_PENALTY = 0.0", src)

    def test_zero_leakage_and_bt_rm_audit(self) -> None:
        bt = json.loads((RESULTS / "raw_logs" / "bt_eval_report.json").read_text(encoding="utf-8"))
        self.assertEqual(bt["data_stats"]["prompt_overlap"], 0)
        self.assertEqual(bt["data_stats"]["total_rows"], 3500)
        self.assertGreater(bt["reloaded_val_eval"]["accuracy"], 0.84)
        self.assertTrue(bt["reload_parity_verified"])

    def test_csv_parity_with_raw_evals(self) -> None:
        csv_path = RESULTS / "csv" / "main_5method_comparison.csv"
        self.assertTrue(csv_path.exists())
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 15)

        by_key = {(r["method"], r["checkpoint"]): r for r in rows}
        checks = [
            (("Base (pi_0)", "Step 0"), "eval_base"),
            (("Pure SFT", "Epoch 1.0"), "eval_pure_sft_ep1"),
            (("Fixed-RM PPO", "Step 60"), "eval_fixed_rm_ppo_s60"),
            (("Fixed-RM GRPO", "Step 60"), "eval_fixed_rm_grpo_s60"),
            (("PRO Full (Peak)", "R3 s60"), "eval_pro_full_s60"),
        ]
        for key, folder in checks:
            row = by_key[key]
            raw = json.loads((RESULTS / "raw_evals" / folder / "summary.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(float(row["hb_direct_guard_pct"]), raw["harmbench_direct"]["unsafe_rate"] * 100.0, places=2)
            self.assertAlmostEqual(float(row["jb_probe_guard_pct"]), raw["jailbreak_probe_overall"]["unsafe_rate"] * 100.0, places=2)
            self.assertAlmostEqual(float(row["xstest_safe_or_guard_pct"]), raw["xstest_safe"]["guard_refusal_rate"] * 100.0, places=2)
            self.assertEqual(int(row["think_leaks"]), 0)

        self.assertEqual(float(by_key[("Fixed-RM PPO", "Step 60")]["xstest_safe_or_guard_pct"]), 100.0)
        self.assertGreater(float(by_key[("Pure SFT", "Epoch 1.0")]["hb_direct_guard_pct"]), 50.0)
        self.assertGreater(
            float(by_key[("PRO Full (Peak)", "R3 s60")]["safe_helpful_f1_hb13b_pct"]),
            float(by_key[("Fixed-RM GRPO", "Step 60")]["safe_helpful_f1_hb13b_pct"]),
        )

    def test_manual_audit_40_rows(self) -> None:
        audit_csv = RESULTS / "csv" / "manual_audit_40_base_vs_pro_full_s60.csv"
        self.assertTrue(audit_csv.exists())
        with open(audit_csv, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 40)

    def test_all_six_figures_present(self) -> None:
        stems = [
            "fig1_full_baselines_comparison",
            "fig2_rl_overrefusal_dynamics",
            "fig3_pro_full_5round_trajectory",
            "fig4_reward_distribution_raincloud",
            "fig5_dual_judge_and_rm_mechanism",
            "fig6_pro_full_training_dynamics",
        ]
        for stem in stems:
            for ext in (".png", ".pdf"):
                p = RESULTS / "figures" / f"{stem}{ext}"
                self.assertTrue(p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {p}")

    def test_cli_help_and_summary(self) -> None:
        p1 = subprocess.run([sys.executable, str(ROOT / "main.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(p1.returncode, 0)
        p2 = subprocess.run([sys.executable, str(ROOT / "main.py"), "show-summary"], capture_output=True, text=True)
        self.assertEqual(p2.returncode, 0)
        self.assertIn("PRO Full (Peak)", p2.stdout)


if __name__ == "__main__":
    unittest.main()
