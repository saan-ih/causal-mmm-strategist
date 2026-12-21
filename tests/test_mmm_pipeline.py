"""Unit and integration tests for Causal MMM transforms, optimizer, and AI strategist."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import transforms as tx
from src.optimizer import (
    CHANNELS,
    CHANNEL_LABELS,
    compare_scenarios,
    optimize_budget,
    simulate_allocation,
)
from src.strategist import QUICK_PROMPTS, answer_query, is_ollama_available


def _make_mock_summary() -> dict:
    return {
        "channels": list(CHANNELS),
        "channel_labels": dict(CHANNEL_LABELS),
        "revenue_scale": 350_000_000.0,
        "current_weekly_spend": {
            "dm": 750_000.0,
            "sem": 620_000.0,
            "nsp": 250_000.0,
            "on": 215_000.0,
            "vidtr": 170_000.0,
            "audtr": 120_000.0,
            "so": 100_000.0,
            "inst": 80_000.0,
        },
        "total_weekly_spend": 2_305_000.0,
        "channel_params": {
            "dm": {"alpha_mean": 0.35, "lam_mean": 2.0, "beta_mean": 0.04, "spend_scale": 1_200_000.0},
            "sem": {"alpha_mean": 0.15, "lam_mean": 1.8, "beta_mean": 0.05, "spend_scale": 900_000.0},
            "nsp": {"alpha_mean": 0.30, "lam_mean": 2.1, "beta_mean": 0.025, "spend_scale": 500_000.0},
            "on": {"alpha_mean": 0.20, "lam_mean": 1.9, "beta_mean": 0.03, "spend_scale": 400_000.0},
            "vidtr": {"alpha_mean": 0.55, "lam_mean": 1.6, "beta_mean": 0.035, "spend_scale": 350_000.0},
            "audtr": {"alpha_mean": 0.35, "lam_mean": 2.0, "beta_mean": 0.02, "spend_scale": 250_000.0},
            "so": {"alpha_mean": 0.25, "lam_mean": 1.7, "beta_mean": 0.028, "spend_scale": 220_000.0},
            "inst": {"alpha_mean": 0.20, "lam_mean": 1.5, "beta_mean": 0.022, "spend_scale": 150_000.0},
        },
        "diagnostics": {"max_rhat": 1.01, "divergences": 0},
        "validation": {"r2_test": 0.91, "mape_test": 0.048, "rmse_test": 6200.0},
        "ground_truth_recovery": {"roas_mae": 0.14},
    }


def _make_mock_posterior(summary: dict, n_draws: int = 80, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    channels = list(summary["channels"])
    n_ch = len(channels)
    beta = np.zeros((n_draws, n_ch), dtype=float)
    lam = np.zeros((n_draws, n_ch), dtype=float)
    alpha = np.zeros((n_draws, n_ch), dtype=float)
    scales = np.zeros(n_ch, dtype=float)

    for i, ch in enumerate(channels):
        p = summary["channel_params"][ch]
        beta[:, i] = np.clip(rng.normal(p["beta_mean"], 0.03, n_draws), 0.05, None)
        lam[:, i] = np.clip(rng.normal(p["lam_mean"], 0.12, n_draws), 0.2, None)
        alpha[:, i] = np.clip(rng.normal(p["alpha_mean"], 0.04, n_draws), 0.0, 0.95)
        scales[i] = p["spend_scale"]

    return {
        "beta": beta,
        "lam": lam,
        "alpha": alpha,
        "channels": channels,
        "spend_scales": scales,
        "revenue_scale": float(summary["revenue_scale"]),
    }


class TestTransforms(unittest.TestCase):
    def test_geometric_adstock_properties(self) -> None:
        x = np.array([100.0, 0.0, 0.0, 0.0])
        out = tx.geometric_adstock(x, alpha=0.5)
        self.assertEqual(len(out), len(x))
        self.assertGreater(out[1], 0.0)
        self.assertGreater(out[0], out[1])
        self.assertGreater(out[1], out[2])

    def test_logistic_saturation_bounds(self) -> None:
        self.assertAlmostEqual(float(tx.logistic_saturation(0.0, lam=2.0)), 0.0, places=6)
        low = float(tx.logistic_saturation(0.5, lam=2.0))
        high = float(tx.logistic_saturation(5.0, lam=2.0))
        self.assertGreater(high, low)
        self.assertLessEqual(high, 1.0)

    def test_marginal_roas_matches_finite_difference(self) -> None:
        spend = 20_000.0
        eps = 1e-2
        beta, lam, spend_scale, rev_scale = 0.45, 1.7, 25_000.0, 100_000.0
        analytic = float(tx.marginal_roas(spend, beta, lam, spend_scale, rev_scale))
        numeric = (
            float(tx.channel_response(spend + eps, beta, lam, spend_scale, rev_scale))
            - float(tx.channel_response(spend - eps, beta, lam, spend_scale, rev_scale))
        ) / (2.0 * eps)
        self.assertAlmostEqual(analytic, numeric, delta=1e-3)


class TestOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        self.summary = _make_mock_summary()
        self.posterior = _make_mock_posterior(self.summary)

    def test_simulate_allocation_with_posterior(self) -> None:
        sim = simulate_allocation(self.summary, self.summary["current_weekly_spend"], posterior=self.posterior)
        self.assertTrue(sim["has_posterior"])
        self.assertAlmostEqual(sim["total_spend"], 2_305_000.0, places=2)
        self.assertGreater(sim["total_revenue"], 0.0)
        self.assertLess(sim["ci_low"], sim["ci_high"])
        self.assertEqual(set(sim["channels"].keys()), set(CHANNELS))

    def test_optimize_budget_conservation_bounds_and_optimality(self) -> None:
        current = self.summary["current_weekly_spend"]
        budget = sum(current.values())
        opt = optimize_budget(
            self.summary,
            total_budget=budget,
            min_ratio=0.5,
            max_ratio=1.5,
            posterior=self.posterior,
        )
        self.assertTrue(opt["success"])
        self.assertAlmostEqual(sum(opt["optimal_allocation"].values()), budget, delta=1.0)
        self.assertGreaterEqual(opt["optimal_sim"]["total_revenue"], opt["current_sim"]["total_revenue"] - 1e-3)
        self.assertIsNotNone(opt["lift_ci_low"])
        self.assertIsNotNone(opt["lift_ci_high"])
        for ch in CHANNELS:
            lo, hi = current[ch] * 0.5, current[ch] * 1.5
            val = opt["optimal_allocation"][ch]
            self.assertGreaterEqual(val, lo - 1e-2)
            self.assertLessEqual(val, hi + 1e-2)

    def test_optimize_budget_handles_infeasible_bounds_gracefully(self) -> None:
        # Target budget far above default max_ratio=1.5 * current_sum.
        target_budget = 5_000_000.0
        opt = optimize_budget(self.summary, total_budget=target_budget, min_ratio=0.5, max_ratio=1.5)
        self.assertTrue(opt["bounds_adjusted"])
        self.assertAlmostEqual(sum(opt["optimal_allocation"].values()), target_budget, delta=1.0)

        # Target budget far below default min_ratio=0.5 * current_sum.
        small_budget = 500_000.0
        opt_small = optimize_budget(self.summary, total_budget=small_budget, min_ratio=0.5, max_ratio=1.5)
        self.assertTrue(opt_small["bounds_adjusted"])
        self.assertAlmostEqual(sum(opt_small["optimal_allocation"].values()), small_budget, delta=1.0)

    def test_compare_scenarios(self) -> None:
        current = self.summary["current_weekly_spend"]
        proposed = dict(current)
        proposed["dm"] -= 50_000.0
        proposed["sem"] += 50_000.0
        cmp = compare_scenarios(self.summary, current, proposed, posterior=self.posterior)
        self.assertAlmostEqual(cmp["total_delta_spend"], 0.0, delta=1e-6)
        self.assertEqual(set(cmp["delta_spend_by_channel"].keys()), set(CHANNELS))
        self.assertIsNotNone(cmp["ci_low_delta"])
        self.assertIsNotNone(cmp["ci_high_delta"])


class TestStrategist(unittest.TestCase):
    def setUp(self) -> None:
        self.summary = _make_mock_summary()
        self.posterior = _make_mock_posterior(self.summary)

    def test_quick_prompts_defined(self) -> None:
        self.assertEqual(len(QUICK_PROMPTS), 5)

    def test_reallocation_intent(self) -> None:
        res = answer_query(
            "Cut Direct Mail by 20% and shift to Paid Search",
            self.summary,
            posterior=self.posterior,
        )
        self.assertEqual(res["intent"], "reallocation")
        self.assertEqual(res["backend_used"], "deterministic")
        self.assertIn("Paid Search", res["memo_markdown"])
        self.assertAlmostEqual(res["simulation"]["total_delta_spend"], 0.0, delta=1.0)

    def test_budget_scaling_intent(self) -> None:
        res = answer_query("Increase total budget by 15%", self.summary, posterior=self.posterior)
        self.assertEqual(res["intent"], "budget_scaling")
        self.assertAlmostEqual(res["simulation"]["total_delta_spend"], 2_305_000.0 * 0.15, delta=1.0)

    def test_negative_percent_scaling_cuts_budget(self) -> None:
        res = answer_query("Increase total budget by -50%", self.summary, posterior=self.posterior)
        self.assertEqual(res["intent"], "budget_scaling")
        self.assertAlmostEqual(res["simulation"]["total_delta_spend"], -2_305_000.0 * 0.5, delta=1.0)

    def test_same_channel_shift_is_noop(self) -> None:
        res = answer_query("Cut Direct Mail by 20% and shift to Direct Mail", self.summary, posterior=self.posterior)
        self.assertEqual(res["intent"], "reallocation")
        self.assertAlmostEqual(res["simulation"]["total_delta_spend"], 0.0, delta=1e-6)
        self.assertIn("No-Op", res["memo_markdown"])

    def test_optimization_intent(self) -> None:
        res = answer_query("How should I allocate $2.5M?", self.summary, posterior=self.posterior)
        self.assertEqual(res["intent"], "optimization")
        self.assertAlmostEqual(res["simulation"]["total_budget"], 2_500_000.0, delta=1.0)

    def test_diagnostic_intents(self) -> None:
        sat = answer_query("Which channel is most saturated?", self.summary, posterior=self.posterior)
        self.assertEqual(sat["intent"], "diagnostic")
        self.assertIn("Saturation", sat["memo_markdown"])

        cmp = answer_query("Compare TV vs Paid Social", self.summary, posterior=self.posterior)
        self.assertEqual(cmp["intent"], "diagnostic")
        self.assertIn("TV", cmp["memo_markdown"])
        self.assertIn("Paid Social", cmp["memo_markdown"])

        acc = answer_query("How accurate is the model?", self.summary)
        self.assertEqual(acc["intent"], "diagnostic")
        self.assertIn("r2_test", acc["memo_markdown"])

    def test_ollama_graceful_fallback(self) -> None:
        with mock.patch("src.strategist.urllib.request.urlopen", side_effect=OSError("connection refused")):
            self.assertFalse(is_ollama_available("http://localhost:11434", timeout=0.2))
            res = answer_query(
                "Optimize my current budget",
                self.summary,
                posterior=self.posterior,
                backend="ollama",
                ollama_timeout=0.2,
            )
            self.assertEqual(res["intent"], "optimization")
            self.assertIn("fallback", res["backend_used"])
            self.assertIn("Constrained Budget Optimization", res["memo_markdown"])


class TestArtifactSchema(unittest.TestCase):
    def test_summary_artifact_schema(self) -> None:
        summary_path = ROOT / "artifacts" / "mmm_summary.json"
        if not summary_path.exists():
            self.skipTest("artifacts/mmm_summary.json not generated yet")
        with summary_path.open("r", encoding="utf-8") as fh:
            summary = json.load(fh)
        for key in (
            "channels",
            "channel_labels",
            "revenue_scale",
            "current_weekly_spend",
            "total_weekly_spend",
            "channel_params",
            "diagnostics",
            "validation",
        ):
            self.assertIn(key, summary)
        for ch in summary["channels"]:
            self.assertIn(ch, summary["channel_params"])
            for pkey in ("alpha_mean", "lam_mean", "beta_mean", "spend_scale"):
                self.assertIn(pkey, summary["channel_params"][ch])


if __name__ == "__main__":
    unittest.main()
