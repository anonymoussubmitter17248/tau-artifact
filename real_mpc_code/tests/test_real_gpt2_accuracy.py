from __future__ import annotations

import unittest

try:
    import torch
    from real_mpc_code.task_accuracy import compute_next_token_metrics, summarize_prompt_suite_metrics
except ModuleNotFoundError:  # pragma: no cover - environment-dependent test skip
    torch = None
    compute_next_token_metrics = None
    summarize_prompt_suite_metrics = None


@unittest.skipIf(torch is None, "torch is not installed in the default local python")
class RealGPT2AccuracyMetricsTest(unittest.TestCase):
    def test_compute_next_token_metrics_reports_top1_top5_and_logit_diffs(self) -> None:
        reference = torch.tensor(
            [[[0, 1, 2, 3, 4, 5, 6, 7]]],
            dtype=torch.int64,
        )
        revealed = reference.clone()
        metrics = compute_next_token_metrics(revealed, reference, frac_bits=0)
        self.assertEqual(metrics["argmax_real"], 7)
        self.assertEqual(metrics["argmax_reference"], 7)
        self.assertTrue(metrics["argmax_match"])
        self.assertTrue(metrics["top5_match"])
        self.assertEqual(metrics["top5_real"], [7, 6, 5, 4, 3])
        self.assertEqual(metrics["top5_reference"], [7, 6, 5, 4, 3])
        self.assertEqual(metrics["mean_abs_logit_diff"], 0.0)
        self.assertEqual(metrics["max_abs_logit_diff"], 0.0)

    def test_compute_next_token_metrics_detects_top1_and_top5_mismatch(self) -> None:
        reference = torch.tensor(
            [[[0, 1, 2, 3, 4, 5, 6, 7]]],
            dtype=torch.int64,
        )
        revealed = torch.tensor(
            [[[7, 6, 5, 4, 3, 2, 1, 0]]],
            dtype=torch.int64,
        )
        metrics = compute_next_token_metrics(revealed, reference, frac_bits=0)
        self.assertFalse(metrics["argmax_match"])
        self.assertFalse(metrics["top5_match"])
        self.assertGreater(metrics["mean_abs_logit_diff"], 0.0)
        self.assertGreater(metrics["max_abs_logit_diff"], 0.0)

    def test_summarize_prompt_suite_metrics_aggregates_rates(self) -> None:
        summary = summarize_prompt_suite_metrics(
            [
                {
                    "argmax_match": True,
                    "top5_match": True,
                    "mean_abs_logit_diff": 0.25,
                    "max_abs_logit_diff": 1.0,
                },
                {
                    "argmax_match": False,
                    "top5_match": True,
                    "mean_abs_logit_diff": 0.75,
                    "max_abs_logit_diff": 3.0,
                },
            ]
        )
        self.assertEqual(summary["prompt_count"], 2)
        self.assertEqual(summary["argmax_match_count"], 1)
        self.assertEqual(summary["top5_match_count"], 2)
        self.assertAlmostEqual(summary["argmax_match_rate"], 0.5)
        self.assertAlmostEqual(summary["top5_match_rate"], 1.0)
        self.assertAlmostEqual(summary["mean_mean_abs_logit_diff"], 0.5)
        self.assertAlmostEqual(summary["worst_max_abs_logit_diff"], 3.0)
        self.assertAlmostEqual(summary["mean_abs_mean_logit_shift"], 0.0)
        self.assertAlmostEqual(summary["mean_centered_mean_abs_logit_diff"], 0.5)
        self.assertAlmostEqual(summary["worst_centered_max_abs_logit_diff"], 3.0)


if __name__ == "__main__":
    unittest.main()
